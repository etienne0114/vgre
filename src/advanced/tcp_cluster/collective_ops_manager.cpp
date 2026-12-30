#include "vgre/advanced/tcp_cluster/internal/collective_ops_manager.h"
#include <algorithm>  // std::sort/min_element/find_if/... (don't rely on transitive includes)
#include "vgre/advanced/tcp_cluster.h"
#include "vgre/common/logger.h"
#include "vgre/common/sockets.h"
#include <cstring>
#include <chrono>
#include "vgre/common/os_backend.h"

namespace vgre {
namespace advanced {

using vgre::common::VGRE_INVALID_SOCKET;


CollectiveOpsManager::CollectiveOpsManager(TCPClusterManager* parent)
    : parent_(parent) {}

namespace {
using Connection = TCPClusterManager::ClientConnection;
using Clock = std::chrono::steady_clock;

// Below VGRE_MAX_PACKET_SIZE_MB's smallest setting (1 MB), header included.
constexpr size_t kChunkBytes = 960 * 1024;
} // namespace

// ── Transport ─────────────────────────────────────────────────────────────────

bool CollectiveOpsManager::connected(const std::shared_ptr<void>& conn) const {
  return static_cast<const Connection*>(conn.get())->active;
}

// The workers that take part in node-wide collectives: connected and past the handshake.
std::vector<std::shared_ptr<void>> CollectiveOpsManager::workers() const {
  std::vector<std::shared_ptr<void>> v;
  std::lock_guard<std::recursive_mutex> lock(parent_->clients_mutex_);
  for (const auto& c : parent_->clients_)
    if (c && c->active && !c->is_authenticating && (!parent_->security_enabled_ || c->security_established)) v.push_back(c);
  return v;
}

// To a worker's connection (master), or to the master (worker, conn null).
bool CollectiveOpsManager::sendPart(const std::shared_ptr<void>& conn, CollectivePartPacket header, const uint8_t* data,
                                    size_t bytes) {
  header.total = bytes;
  std::vector<uint8_t> packet;
  size_t offset = 0;
  do {
    const size_t n = std::min(kChunkBytes, bytes - offset);
    header.offset = offset;
    packet.resize(sizeof(header) + n);
    memcpy(packet.data(), &header, sizeof(header));
    if (n) memcpy(packet.data() + sizeof(header), data + offset, n);
    VGREResult r;
    if (conn) {
      auto c = std::static_pointer_cast<Connection>(conn);
      std::lock_guard<std::recursive_mutex> lock(parent_->clients_mutex_);
      if (!c->active) return false;
      r = parent_->send_packet(c->socket_fd, PacketType::COLLECTIVE_PART, packet.data(), packet.size(), c->secure_channel.get());
      if (r == VGREResult::SUCCESS) parent_->flush_tx_queues(c); // now, not at the server loop's next turn
    } else {
      vgre::common::vgre_socket_t fd;
      {
        std::lock_guard<std::mutex> lock(parent_->client_mutex_);
        fd = parent_->client_fd_;
      }
      if (fd == VGRE_INVALID_SOCKET) return false;
      r = parent_->send_packet(fd, PacketType::COLLECTIVE_PART, packet.data(), packet.size(), nullptr);
    }
    if (r != VGREResult::SUCCESS) return false;
    offset += n;
  } while (offset < bytes);
  return true;
}

void CollectiveOpsManager::sendFailure(const std::shared_ptr<void>& conn, const CollectiveGather::Key& key, uint32_t flags,
                                       VGREResult why) {
  CollectivePartPacket h{};
  h.key[0] = key.first;
  h.key[1] = key.second;
  h.rank = static_cast<uint32_t>(why);
  h.flags = flags | kCollectivePartFail;
  sendPart(conn, h, nullptr, 0);
}

// ── Gathers ───────────────────────────────────────────────────────────────────

// Why a gather that is not open here cannot be: SUCCESS if it can.
VGREResult CollectiveOpsManager::refusalLocked(const CollectiveGather::Key& key, const CollectiveGather::Key& session) const {
  if (broken_.count(session)) return VGREResult::ERR_IO;
  const auto it = failed_.find(key);
  return it == failed_.end() ? VGREResult::SUCCESS : it->second;
}

void CollectiveOpsManager::failLocked(CollectiveGather& g, VGREResult why) {
  g.state = CollectiveGather::State::Failed;
  g.error = why;
  auto it = gathers_.find(g.key);
  if (parent_->isMaster() && failed_.emplace(g.key, why).second) {
    failedOrder_.push_back(g.key);
    if (failedOrder_.size() > 4096) {
      failed_.erase(failedOrder_.front());
      failedOrder_.pop_front();
    }
  }
  cv_.notify_all();
  if (it != gathers_.end() && it->second.get() == &g) gathers_.erase(it);
}

// Every part is in.
void CollectiveOpsManager::finishLocked(CollectiveGather& g) {
  g.state = CollectiveGather::State::Done;
  if (g.session == g.key && !g.from.empty()) { // kept while the cluster runs: its later gathers refer to it
    auto& v = sessions_[g.key];
    for (const auto& kv : g.from)
      if (std::find(v.begin(), v.end(), kv.second) == v.end()) v.push_back(kv.second);
  }
  gathers_.erase(g.key); // the callers hold the gather
  cv_.notify_all();
}

// The other processes of a failed gather. (A gather no longer changes once it has ended.)
void CollectiveOpsManager::tellFailure(const CollectiveGather& g) {
  if (!parent_->isMaster()) return sendFailure(nullptr, g.key, 0, g.error);
  std::vector<std::shared_ptr<void>> to;
  auto add = [&](const std::shared_ptr<void>& c) {
    if (std::find(to.begin(), to.end(), c) == to.end()) to.push_back(c);
  };
  for (const auto& kv : g.from) add(kv.second);
  for (const auto& kv : g.incoming) add(kv.second.conn);
  for (const auto& c : to) sendFailure(c, g.key, 0, g.error);
}

// Master: the gather is complete; each worker process gets the parts it did not send.
void CollectiveOpsManager::deliver(const CollectiveGather& g) {
  std::vector<std::shared_ptr<void>> to;
  for (const auto& kv : g.from)
    if (std::find(to.begin(), to.end(), kv.second) == to.end()) to.push_back(kv.second);
  for (const auto& conn : to)
    for (const auto& part : g.parts) {
      const auto f = g.from.find(part.first);
      if (f != g.from.end() && f->second == conn) continue;
      CollectivePartPacket h{};
      h.key[0] = g.key.first;
      h.key[1] = g.key.second;
      h.expected = g.expected;
      h.rank = part.first;
      if (!sendPart(conn, h, part.second.data(), part.second.size())) {
        VGRE_LOG_ERROR("TCPCluster", "collective: a worker did not take the result");
        break;
      }
    }
}

std::shared_ptr<CollectiveGather> CollectiveOpsManager::gatherPost(const CollectiveGather::Key& key,
                                                                   const CollectiveGather::Key& session, uint32_t expected,
                                                                   uint32_t rank, std::vector<uint8_t> data, int timeoutMs) {
  std::shared_ptr<CollectiveGather> g;
  const std::vector<uint8_t>* mine = nullptr;
  bool done = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto& slot = gathers_[key];
    if (!slot) {
      const VGREResult why = refusalLocked(key, session);
      if (why != VGREResult::SUCCESS) {
        gathers_.erase(key);
        g = std::make_shared<CollectiveGather>();
        g->state = CollectiveGather::State::Failed;
        g->error = why;
        return g;
      }
      slot = std::make_shared<CollectiveGather>();
      slot->key = key;
      slot->session = session;
      slot->expected = expected;
    }
    g = slot;
    if (g->expected != expected || g->parts.count(rank) || g->incoming.count(rank)) {
      failLocked(*g, VGREResult::ERR_INVALID_VALUE);
    } else {
      mine = &g->parts.emplace(rank, std::move(data)).first->second;
      g->deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
      if (g->parts.size() == g->expected) {
        done = true;
        finishLocked(*g);
      }
    }
  }
  if (!mine) {
    tellFailure(*g);
  } else if (parent_->isMaster()) {
    if (done) deliver(*g);
  } else {
    CollectivePartPacket h{};
    h.key[0] = key.first;
    h.key[1] = key.second;
    h.session[0] = session.first;
    h.session[1] = session.second;
    h.expected = expected;
    h.rank = rank;
    if (!sendPart(nullptr, h, mine->data(), mine->size())) gatherCancel(g, VGREResult::ERR_IO);
  }
  return g;
}

VGREResult CollectiveOpsManager::gatherWait(const std::shared_ptr<CollectiveGather>& g, bool wait) {
  std::unique_lock<std::mutex> lock(mu_);
  for (;;) {
    if (g->state == CollectiveGather::State::Done) return VGREResult::SUCCESS;
    if (g->state == CollectiveGather::State::Failed) return g->error;
    VGREResult why = VGREResult::SUCCESS;
    if (!parent_->isEnabled() || (!parent_->isMaster() && !parent_->hasMaster())) why = VGREResult::ERR_IO;
    if (why == VGREResult::SUCCESS && Clock::now() >= g->deadline) why = VGREResult::ERR_TIMEOUT;
    if (why != VGREResult::SUCCESS) {
      failLocked(*g, why);
      lock.unlock();
      tellFailure(*g);
      return why;
    }
    if (!wait) return VGREResult::ERR_BUSY;
    cv_.wait_for(lock, std::chrono::milliseconds(100)); // and look at the connection again
  }
}

void CollectiveOpsManager::gatherCancel(const std::shared_ptr<CollectiveGather>& g, VGREResult why) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (g->state != CollectiveGather::State::Pending) return;
    failLocked(*g, why);
  }
  tellFailure(*g);
}

// A worker asks the master, which knows every pending gather; a pending one on a worker has
// posted to the master, so it is told as of any failure.
void CollectiveOpsManager::sessionCancel(const CollectiveGather::Key& session) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    broken_.insert(session);
  }
  if (parent_->isMaster()) return sweep();
  CollectivePartPacket h{};
  h.key[0] = session.first;
  h.key[1] = session.second;
  h.flags = kCollectivePartFail | kCollectivePartSession;
  sendPart(nullptr, h, nullptr, 0);
}

void CollectiveOpsManager::onPart(const std::shared_ptr<void>& conn, const uint8_t* payload, size_t size) {
  CollectivePartPacket h;
  if (size < sizeof(h)) return;
  memcpy(&h, payload, sizeof(h));
  const uint8_t* data = payload + sizeof(h);
  const size_t n = size - sizeof(h);
  if (h.flags & kCollectivePartNode) return onNodePart(conn, h, data, n);

  const CollectiveGather::Key key{h.key[0], h.key[1]};
  if (h.flags & kCollectivePartSession) return sessionCancel(key);
  std::shared_ptr<CollectiveGather> g;
  bool done = false;
  VGREResult refused = VGREResult::SUCCESS;
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = gathers_.find(key);
    if (it == gathers_.end()) {
      // A worker's process posts before the master answers: this one was given up.
      if (!conn || (h.flags & kCollectivePartFail) || h.expected == 0) return;
      refused = refusalLocked(key, {h.session[0], h.session[1]});
      if (refused == VGREResult::SUCCESS) {
        it = gathers_.emplace(key, std::make_shared<CollectiveGather>()).first;
        it->second->key = key;
        it->second->session = {h.session[0], h.session[1]};
        it->second->expected = h.expected;
      }
    }
    if (refused == VGREResult::SUCCESS) {
      g = it->second;
      if (h.flags & kCollectivePartFail) {
        failLocked(*g, static_cast<VGREResult>(h.rank));
      } else {
        const bool fresh = !g->incoming.count(h.rank);
        auto& in = g->incoming[h.rank];
        if (fresh) {
          in.conn = conn;
          in.total = h.total;
        }
        if (g->expected != h.expected || g->parts.count(h.rank) || in.conn != conn || in.total != h.total ||
            h.offset != in.data.size() || n > h.total - h.offset) {
          failLocked(*g, VGREResult::ERR_INVALID_VALUE);
        } else {
          in.data.insert(in.data.end(), data, data + n);
          if (in.data.size() == in.total) {
            g->parts.emplace(h.rank, std::move(in.data));
            if (conn) g->from.emplace(h.rank, conn);
            g->incoming.erase(h.rank);
            if (g->parts.size() == g->expected) {
              done = true;
              finishLocked(*g);
            }
          }
        }
      }
      if (g->state == CollectiveGather::State::Pending) return;
    }
  }
  if (!g) { // told once, when its data starts
    if (h.offset == 0) sendFailure(conn, key, 0, refused);
    return;
  }
  if (!parent_->isMaster()) return;
  if (done) deliver(*g);
  else tellFailure(*g);
}

void CollectiveOpsManager::sweep() {
  std::vector<std::shared_ptr<CollectiveGather>> gone;
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& kv : gathers_) {
      const auto& g = kv.second;
      bool alive = !broken_.count(g->session);
      for (const auto& f : g->from) alive = alive && connected(f.second);
      for (const auto& f : g->incoming) alive = alive && connected(f.second.conn);
      const auto s = sessions_.find(g->session);
      if (s != sessions_.end())
        for (const auto& c : s->second) alive = alive && connected(c);
      if (!alive) gone.push_back(g);
    }
    for (const auto& g : gone) failLocked(*g, VGREResult::ERR_IO);
  }
  for (const auto& g : gone) tellFailure(*g);
}

void CollectiveOpsManager::reset() {
  std::lock_guard<std::mutex> lock(mu_);
  while (!gathers_.empty()) {
    auto g = gathers_.begin()->second;
    failLocked(*g, VGREResult::ERR_IO);
  }
  inbox_.clear();
  sessions_.clear();
  broken_.clear();
  failed_.clear();
  failedOrder_.clear();
  cv_.notify_all();
}

} // namespace advanced
} // namespace vgre
