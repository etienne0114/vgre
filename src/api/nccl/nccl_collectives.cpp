// NCCL's reductions, broadcast and all-gather (nccl.h 2.28), and the posting of a collective
// that these and nccl_p2p.cpp's all-to-all, gather and scatter share.

#include "vgre/api/nccl_internal.h"

#include <cstring>
#include <string>

using namespace vgre_nccl;

namespace {

// the reduction as this rank applies it
ncclResult_t resolveOp(ncclComm* c, ncclRedOp_t op, ncclDataType_t dt, RedUse& u, const char* what) {
    const int o = static_cast<int>(op);
    const bool integer = dt <= ncclUint64;
    switch (o) {
        case ncclSum: u.red = Red::Sum; return ncclSuccess;
        case ncclProd: u.red = Red::Prod; return ncclSuccess;
        case ncclMax: u.red = Red::Max; return ncclSuccess;
        case ncclMin: u.red = Red::Min; return ncclSuccess;
        case ncclAvg:
            // NCCL's average: integers summed then divided, floats each scaled by 1/n then summed
            if (integer) {
                u.red = Red::SumPostDiv;
            } else {
                u.red = Red::PreMulSum;
                storeAs(dt, u.imm, 1.0 / c->cl->n);
            }
            return ncclSuccess;
        default: break;
    }
    const int i = o - ncclNumOps;
    if (o < ncclNumOps || i >= static_cast<int>(c->preMul.size()) || !c->preMul[static_cast<size_t>(i)])
        return err(c, ncclInvalidArgument, std::string(what) + ": invalid reduction operation " + std::to_string(o));
    const PreMul& p = *c->preMul[static_cast<size_t>(i)];
    if (p.dt != dt)
        return err(c, ncclInvalidArgument, std::string(what) + ": the PreMulSum operation was created for another datatype");
    u.red = Red::PreMulSum;
    u.deviceScalar = p.device;
    u.scalarPtr = p.ptr;
    std::memcpy(u.imm, p.imm, sizeof u.imm);
    if (p.device) hostOperand(const_cast<void*>(p.ptr));   // read when the operation runs
    return ncclSuccess;
}

}  // namespace

// a collective: argument checks as NCCL's, then this rank's part posted as the
// communicator's next collective
ncclResult_t vgre_nccl::collective(const char* what, Kind kind, ncclComm* c, const void* send, void* recv, size_t count,
                        ncclDataType_t dt, int op, int root, int need, double bytes) {
    if (const ncclResult_t r = checkComm(c, what)) return r;
    if (!validType(dt)) return err(c, ncclInvalidArgument, std::string(what) + ": invalid datatype " + std::to_string(dt));
    const int n = c->cl->n;
    if (root < 0 || root >= n) return err(c, ncclInvalidArgument, std::string(what) + ": invalid root " + std::to_string(root));
    if (count && (((need & kSend) && !send) || ((need & kRecv) && !recv)))
        return err(c, ncclInvalidArgument, std::string(what) + ": a buffer is NULL");
    Part p;
    p.send = send;
    p.recv = recv;
    p.count = count;
    p.dt = dt;
    p.root = root;
    if (kind == Kind::AllReduce || kind == Kind::Reduce || kind == Kind::ReduceScatter)
        if (const ncclResult_t r = resolveOp(c, static_cast<ncclRedOp_t>(op), dt, p.op, what)) return r;
    return submit(
        c, [c, kind, p] { return post(*c->cl, c->cl->colls, c->collSeq++, kind, c->cl->n, c->rank, p); }, nullptr,
        bytes * static_cast<double>(count * elemSize(dt)), what);
}

extern "C" {

ncclResult_t ncclReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t op, int root,
                        ncclComm_t comm, cudaStream_t stream) {
    VGRE_NCCL_CALL(ncclReduce, sendbuff, recvbuff, count, datatype, op, root, comm, stream);
    VGRE_NCCL_OPERANDS(sendbuff, recvbuff, vgre_nccl::comm(comm));
    const bool isRoot = comm && comm->rank == root;
    return collective("ncclReduce", Kind::Reduce, comm, sendbuff, recvbuff, count, datatype, op, root, kSend | (isRoot ? kRecv : 0), 1.0);
}

ncclResult_t ncclBcast(void* buff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm, cudaStream_t stream) {
    VGRE_NCCL_CALL(ncclBcast, buff, count, datatype, root, comm, stream);
    VGRE_NCCL_OPERANDS(buff, vgre_nccl::comm(comm));
    return collective("ncclBcast", Kind::Broadcast, comm, buff, buff, count, datatype, -1, root, kSend | kRecv, 1.0);
}

ncclResult_t ncclBroadcast(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm,
                           cudaStream_t stream) {
    VGRE_NCCL_CALL(ncclBroadcast, sendbuff, recvbuff, count, datatype, root, comm, stream);
    VGRE_NCCL_OPERANDS(sendbuff, recvbuff, vgre_nccl::comm(comm));
    const bool isRoot = comm && comm->rank == root;
    return collective("ncclBroadcast", Kind::Broadcast, comm, sendbuff, recvbuff, count, datatype, -1, root,
                      kRecv | (isRoot ? kSend : 0), 1.0);
}

ncclResult_t ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t op,
                           ncclComm_t comm, cudaStream_t stream) {
    VGRE_NCCL_CALL(ncclAllReduce, sendbuff, recvbuff, count, datatype, op, comm, stream);
    VGRE_NCCL_OPERANDS(sendbuff, recvbuff, vgre_nccl::comm(comm));
    const double f = comm ? 2.0 * ringFactor(comm->cl->n) : 0.0;
    return collective("ncclAllReduce", Kind::AllReduce, comm, sendbuff, recvbuff, count, datatype, op, 0, kSend | kRecv, f);
}

ncclResult_t ncclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype, ncclRedOp_t op,
                               ncclComm_t comm, cudaStream_t stream) {
    VGRE_NCCL_CALL(ncclReduceScatter, sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
    VGRE_NCCL_OPERANDS(sendbuff, recvbuff, vgre_nccl::comm(comm));
    const double f = comm ? comm->cl->n * ringFactor(comm->cl->n) : 0.0;
    return collective("ncclReduceScatter", Kind::ReduceScatter, comm, sendbuff, recvbuff, recvcount, datatype, op, 0, kSend | kRecv, f);
}

ncclResult_t ncclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype, ncclComm_t comm,
                           cudaStream_t stream) {
    VGRE_NCCL_CALL(ncclAllGather, sendbuff, recvbuff, sendcount, datatype, comm, stream);
    VGRE_NCCL_OPERANDS(sendbuff, recvbuff, vgre_nccl::comm(comm));
    const double f = comm ? comm->cl->n * ringFactor(comm->cl->n) : 0.0;
    return collective("ncclAllGather", Kind::AllGather, comm, sendbuff, recvbuff, sendcount, datatype, -1, 0, kSend | kRecv, f);
}

}  // extern "C"
