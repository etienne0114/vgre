// Automatic GPU selection, per launch size: which tier (CPU or GPU) a launch runs on.
//
// Both tiers produce bit-identical results (the GPU tier is compiled in exact-math
// mode), so the choice is only about time. The first launch of a size runs on the CPU,
// the second on the GPU; afterwards the faster one by its running estimate (an
// exponential moving average of its measured times, so a tier that slows down — a busy
// GPU, thermal throttling, other work on the CPU — loses its place as soon as its
// average passes the other's). The tier not chosen is re-measured now and then, at
// intervals that double while the choice stands (16, 32, … 1024 launches) and restart
// at 16 when it flips, so a tier that has become faster is found too.
#pragma once

#include <cstdint>

namespace vgre::core {

class TierChooser {
public:
    enum Tier { Cpu = 0, Gpu = 1 };
    static constexpr uint64_t kFirstProbe = 16, kMaxProbe = 1024;
    static constexpr double kAlpha = 0.25;   // weight of a new measurement in the average

    // The tier for the next launch.
    Tier choose() const {
        if (est_[Cpu] < 0) return Cpu;
        if (est_[Gpu] < 0) return Gpu;
        const Tier best = preferred();
        return launches_ >= nextProbe_ ? other(best) : best;
    }
    // A launch ran on `t` in `ns` nanoseconds (a GPU launch the device declined: pass
    // `declined`, which makes the GPU count as never faster until it is next probed).
    void record(Tier t, double ns, bool declined = false) {
        const Tier before = est_[Cpu] >= 0 && est_[Gpu] >= 0 ? preferred() : Cpu;
        const bool probe = est_[Cpu] >= 0 && est_[Gpu] >= 0 && launches_ >= nextProbe_ && t == other(before);
        if (declined) est_[t] = kNever;
        else if (est_[t] < 0 || est_[t] == kNever || probe) est_[t] = ns;   // first, or a fresh look
        else est_[t] = (1.0 - kAlpha) * est_[t] + kAlpha * ns;
        ++launches_;
        if (probe) {
            interval_ = preferred() == before ? (interval_ * 2 > kMaxProbe ? kMaxProbe : interval_ * 2) : kFirstProbe;
            nextProbe_ = launches_ + interval_;
        } else if (est_[Cpu] >= 0 && est_[Gpu] >= 0 && preferred() != before && launches_ > 2) {
            interval_ = kFirstProbe;   // the average flipped the choice: watch the other closely again
            nextProbe_ = launches_ + interval_;
        }
    }
    double estimate(Tier t) const { return est_[t]; }
    uint64_t launches() const { return launches_; }
    uint64_t nextProbe() const { return nextProbe_; }

private:
    static constexpr double kNever = 1e300;
    Tier preferred() const { return est_[Gpu] < est_[Cpu] ? Gpu : Cpu; }
    static Tier other(Tier t) { return t == Cpu ? Gpu : Cpu; }
    double est_[2] = {-1.0, -1.0};
    uint64_t launches_ = 0;
    uint64_t interval_ = kFirstProbe;
    uint64_t nextProbe_ = 2 + kFirstProbe;   // after the two first measurements
};

}  // namespace vgre::core
