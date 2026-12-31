// NCCL's send and receive, all-to-all, gather and scatter (nccl.h 2.28).

#include "vgre/api/nccl_internal.h"

#include <string>

using namespace vgre_nccl;

namespace {

ncclResult_t p2p(const char* what, ncclComm* c, const void* send, void* recv, size_t count, ncclDataType_t dt, int peer) {
    if (const ncclResult_t r = checkComm(c, what)) return r;
    if (!validType(dt)) return err(c, ncclInvalidArgument, std::string(what) + ": invalid datatype " + std::to_string(dt));
    if (peer < 0 || peer >= c->cl->n) return err(c, ncclInvalidArgument, std::string(what) + ": invalid peer " + std::to_string(peer));
    if (count && !send && !recv) return err(c, ncclInvalidArgument, std::string(what) + ": the buffer is NULL");
    Part p;
    p.send = send;
    p.recv = recv;
    p.count = count;
    p.dt = dt;
    const bool isSend = send != nullptr || recv == nullptr;
    return submit(
        c,
        [c, p, peer, isSend] {
            return isSend ? postP2P(*c->cl, c->rank, peer, c->sendSeq[peer]++, 0, p)
                          : postP2P(*c->cl, peer, c->rank, c->recvSeq[peer]++, 1, p);
        },
        nullptr, static_cast<double>(count * elemSize(dt)), what);
}

}  // namespace

extern "C" {

ncclResult_t ncclAlltoAll(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclComm_t comm,
                          cudaStream_t stream) {
    VGRE_NCCL_CALL(ncclAlltoAll, sendbuff, recvbuff, count, datatype, comm, stream);
    VGRE_NCCL_OPERANDS(sendbuff, recvbuff, vgre_nccl::comm(comm));
    const double f = comm ? comm->cl->n * ringFactor(comm->cl->n) : 0.0;
    return collective("ncclAlltoAll", Kind::AlltoAll, comm, sendbuff, recvbuff, count, datatype, -1, 0, kSend | kRecv, f);
}

ncclResult_t ncclGather(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm,
                        cudaStream_t stream) {
    VGRE_NCCL_CALL(ncclGather, sendbuff, recvbuff, count, datatype, root, comm, stream);
    VGRE_NCCL_OPERANDS(sendbuff, recvbuff, vgre_nccl::comm(comm));
    const bool isRoot = comm && comm->rank == root;
    const double f = comm && isRoot ? comm->cl->n * ringFactor(comm->cl->n) : 1.0;
    return collective("ncclGather", Kind::Gather, comm, sendbuff, recvbuff, count, datatype, -1, root, kSend | (isRoot ? kRecv : 0), f);
}

ncclResult_t ncclScatter(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm,
                         cudaStream_t stream) {
    VGRE_NCCL_CALL(ncclScatter, sendbuff, recvbuff, count, datatype, root, comm, stream);
    VGRE_NCCL_OPERANDS(sendbuff, recvbuff, vgre_nccl::comm(comm));
    const bool isRoot = comm && comm->rank == root;
    const double f = comm && isRoot ? comm->cl->n * ringFactor(comm->cl->n) : 1.0;
    return collective("ncclScatter", Kind::Scatter, comm, sendbuff, recvbuff, count, datatype, -1, root, kRecv | (isRoot ? kSend : 0), f);
}

ncclResult_t ncclSend(const void* sendbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm, cudaStream_t stream) {
    VGRE_NCCL_CALL(ncclSend, sendbuff, count, datatype, peer, comm, stream);
    VGRE_NCCL_OPERANDS(sendbuff, vgre_nccl::comm(comm));
    if (count && !sendbuff) return err(comm, ncclInvalidArgument, "ncclSend: sendbuff is NULL");
    static const char kZero = 0;   // a zero-count send still matches a receive
    return p2p("ncclSend", comm, sendbuff ? sendbuff : &kZero, nullptr, count, datatype, peer);
}

ncclResult_t ncclRecv(void* recvbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm, cudaStream_t stream) {
    VGRE_NCCL_CALL(ncclRecv, recvbuff, count, datatype, peer, comm, stream);
    VGRE_NCCL_OPERANDS(recvbuff, vgre_nccl::comm(comm));
    if (count && !recvbuff) return err(comm, ncclInvalidArgument, "ncclRecv: recvbuff is NULL");
    static char zero = 0;
    return p2p("ncclRecv", comm, nullptr, recvbuff ? recvbuff : &zero, count, datatype, peer);
}

}  // extern "C"
