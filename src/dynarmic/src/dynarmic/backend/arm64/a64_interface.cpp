// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <thread>
#include <vector>

#include <boost/icl/interval_set.hpp>
#include "common/assert.h"
#include "common/common_types.h"

#include "dynarmic/backend/arm64/a64_address_space.h"
#include "dynarmic/backend/arm64/a64_jitstate.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opt_passes.h"

#ifdef _MSC_VER
#    include <intrin.h>
#endif

namespace Dynarmic::A64 {

using namespace Backend::Arm64;

namespace {

/// Discards instructions this thread fetched before now: a context synchronization event.
inline void InstructionSynchronizationBarrier() {
#ifdef _MSC_VER
    __isb(_ARM64_BARRIER_SY);
#else
    __asm__ volatile("isb" ::: "memory");
#endif
}

}  // namespace

/// Each Jit keeps the blocks it looked up in a table of this size, so its dispatcher takes no lock for them.
constexpr std::size_t lookup_cache_size = 1 << 13;

constexpr std::size_t LookupCacheIndex(u64 descriptor) {
    return static_cast<std::size_t>((descriptor >> 2) ^ (descriptor >> 15) ^ (descriptor >> 37)) & (lookup_cache_size - 1);
}

/// Whether two Jits' configs emit the same code, so that they can share it: every UserConfig field
/// the arm64 A64 emitter and translator read, except the per-Jit ones read through the JIT state.
static bool EmitSameCode(const UserConfig& a, const UserConfig& b) {
    return a.page_table == b.page_table && a.page_table_address_space_bits == b.page_table_address_space_bits &&
           a.page_table_pointer_mask == b.page_table_pointer_mask && a.page_table_log2_stride == b.page_table_log2_stride &&
           a.page_table_marked_bit == b.page_table_marked_bit && a.page_table_sign_extension == b.page_table_sign_extension &&
           a.silently_mirror_page_table == b.silently_mirror_page_table &&
           a.absolute_offset_page_table == b.absolute_offset_page_table &&
           a.detect_misaligned_access_via_page_table == b.detect_misaligned_access_via_page_table &&
           a.only_detect_misalignment_via_page_table_on_page_boundary == b.only_detect_misalignment_via_page_table_on_page_boundary &&
           a.fastmem_pointer == b.fastmem_pointer && a.recompile_on_fastmem_failure == b.recompile_on_fastmem_failure &&
           a.fastmem_address_space_bits == b.fastmem_address_space_bits && a.silently_mirror_fastmem == b.silently_mirror_fastmem &&
           a.optimizations == b.optimizations && a.unsafe_optimizations == b.unsafe_optimizations &&
           a.hook_isb == b.hook_isb && a.hook_data_cache_operations == b.hook_data_cache_operations &&
           a.cntfrq_el0 == b.cntfrq_el0 && a.ctr_el0 == b.ctr_el0 && a.dczid_el0 == b.dczid_el0 &&
           a.check_halt_on_memory_access == b.check_halt_on_memory_access && a.wall_clock_cntpct == b.wall_clock_cntpct &&
           a.enable_cycle_counting == b.enable_cycle_counting &&
           a.define_unpredictable_behaviour == b.define_unpredictable_behaviour &&
           a.very_verbose_debugging_output == b.very_verbose_debugging_output &&
           a.code_cache_size == b.code_cache_size && a.code_cache_region_size == b.code_cache_region_size;
}

/// The code, block map and links of one or more Jits (UserConfig::shared_code_cache). Code runs
/// while other Jits compile: lookups read the block map without a lock, emitting and invalidating
/// take `mutex` exclusively, and a link changes with one aligned store. A dropped block's code stays
/// until a full clear, which waits until no Jit runs code. Each Jit marks in its own `running` flag
/// whether it runs code, so entering and leaving touch no cache line other Jits write.
struct SharedCodeCache final {
    struct Member {
        volatile u32* halt_reason;
        const std::atomic<bool>* running;
    };

    /// Builds the cache for the first Jit; later Jits must emulate the same process.
    void Attach(Member member, const UserConfig& jit_conf, A64AddressSpace::LookupBlock lookup_block) {
        {
            // Not under `mutex`: making the address space registers it with the fault handler, whose
            // lock the fault path holds while it takes `mutex`. A Jit uses the cache only after its own
            // Attach, and a fault needs code, so nothing else reads `address_space` meanwhile.
            std::scoped_lock init_lock{init_mutex};
            if (!address_space) {
                conf.emplace(jit_conf);
                conf->shared_code_cache.reset();  // the cache must not own itself
                address_space.emplace(*conf, lookup_block);
                address_space->SetFastmemCallback([this](u64 host_pc) {
                    // Faults come from JIT code, which never runs while its thread holds `mutex`.
                    // A fault drops at most the one block it happened in. That block's code stays and stays correct
                    // (its fastmem accesses take the slow path), its links are gone, and slot_drops makes every
                    // Jit look the block up again, so no Jit has to be halted for it.
                    std::unique_lock fault_lock{mutex};
                    fault_count.fetch_add(1, std::memory_order_relaxed);
                    return address_space->HandleFastmemFault(host_pc);
                });
                address_space->SetBlockDroppedCallback([this](IR::LocationDescriptor descriptor) {
                    slot_drops[LookupCacheIndex(descriptor.Value())].fetch_add(1, std::memory_order_release);
                    drops.fetch_add(1, std::memory_order_release);
                });
            } else {
                ASSERT(EmitSameCode(jit_conf, *conf));
            }
        }
        std::unique_lock lock{mutex};
        members.push_back(member);
    }

    void Detach(Member member) {
        std::unique_lock lock{mutex};
        std::erase_if(members, [&](const Member& other) { return other.halt_reason == member.halt_reason; });
    }

    /// Marks a Jit as running code; waits out a requested full clear first. The flag is stored
    /// before pending_clear is read and TryClear reads the flags after pending_clear is set (all
    /// sequentially consistent), so either the Jit sees the clear or the clear sees the Jit.
    /// Once this returns true, no clear can happen until the Jit leaves, and `clears` counts every
    /// clear made before.
    ///
    /// False if the Jit was asked to halt for another reason while it waited: it is then not running, and its
    /// caller returns that halt. Another Jit can keep the clear waiting for as long as a callback of its guest
    /// code takes, and a pause, an interrupt or the debugger must not wait with it.
    bool Enter(std::atomic<bool>& running, UserConfig::Counters* counters, const volatile u32* halt_reason) {
        for (u32 waits = 0;; ++waits) {
            running.store(true);
            if (!pending_clear.load()) {
                return true;
            }
            running.store(false);
            TryClear(counters);
            if (!pending_clear.load()) {
                continue;
            }
            if ((Atomic::Load(halt_reason) & ~static_cast<u32>(HaltReason::CacheInvalidation)) != 0) {
                return false;
            }
            // The other Jits were halted and leave their code within a block or two; one in a callback can
            // take long, so stop burning the core after a moment.
            if (waits < 64) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds{100});
            }
        }
    }

    void Leave(std::atomic<bool>& running, UserConfig::Counters* counters) {
        running.store(false);
        if (pending_clear.load()) {
            TryClear(counters);
        }
    }

    void RequestClearLocked() {
        pending_clear.store(true);
        HaltAllLocked();
    }

    /// Blocks are gone: Jits must leave the code, which drops their return stack buffers, and
    /// forget their looked up blocks. `entering` is not halted: it is about to run and does so
    /// before it runs.
    void DroppedBlocksLocked(const volatile u32* entering = nullptr) {
        epoch.fetch_add(1);
        HaltAllLocked(entering);
    }

    /// Drops the blocks of invalidated guest code. With one Jit nothing runs the code; with more,
    /// links change at once and the dropped code stays until a full clear, so a Jit still in it
    /// finishes as before the invalidation.
    void ApplyRangesLocked(const volatile u32* entering = nullptr) {
        if (pending_ranges.empty()) {
            return;
        }
        if (address_space->InvalidateCacheRanges(pending_ranges)) {
            DroppedBlocksLocked(entering);
        }
        pending_ranges.clear();
        has_pending_ranges.store(false, std::memory_order_release);
    }

    void HaltAllLocked(const volatile u32* except = nullptr) {
        for (const Member& member : members) {
            if (member.halt_reason != except) {
                Atomic::Or(member.halt_reason, static_cast<u32>(HaltReason::CacheInvalidation));
            }
        }
    }

    void ClearLocked(UserConfig::Counters* counters, bool full) {
        if (counters) {
            ++counters->cache_clears;
            counters->full_clears += full;
        }
        address_space->ClearCache();
        pending_ranges.clear();
        has_pending_ranges.store(false, std::memory_order_release);
        epoch.fetch_add(1);
        clears.fetch_add(1);
        clear_is_full = false;
        pending_clear.store(false);
        used_code_bytes.store(0, std::memory_order_relaxed);
    }

    /// Adds to `counters` what all Jits' code lost since any Jit last asked.
    void TakeDroppedStats(UserConfig::Counters& counters) {
        std::shared_lock lock{mutex};
        std::scoped_lock stats_lock{stats_mutex};
        const auto& stats = address_space->GetCompileStats();
        counters.blocks_invalidated += stats.blocks_invalidated - counted.blocks_invalidated;
        counters.invalidated_bytes += stats.invalidated_bytes - counted.invalidated_bytes;
        counters.fastmem_recompiles += stats.fastmem_recompiles - counted.fastmem_recompiles;
        counted = stats;
    }

    std::shared_mutex mutex;
    std::mutex init_mutex;  ///< Attach's, while it makes the address space
    std::optional<UserConfig> conf;
    std::optional<A64AddressSpace> address_space;
    std::vector<Member> members;
    /// Bumped when blocks are dropped or cleared.
    std::atomic<u64> epoch{0};
    /// Bumped by each clear, before pending_clear is reset: the code memory may be reused from then on.
    std::atomic<u64> clears{0};
    /// Blocks dropped per lookup table slot: a looked up block is good while its slot's count is the one it was
    /// stored with. Written under `mutex` held exclusively, read without it.
    std::array<std::atomic<u32>, lookup_cache_size> slot_drops{};
    /// All blocks dropped so far: tells a Jit that there are new dropped-block statistics to take.
    std::atomic<u64> drops{0};
    /// Fastmem faults, handled on the exception thread, not yet added to any Jit's counters.
    std::atomic<u64> fault_count{0};
    /// InvalidateCacheRange calls that halted the Jits, not yet added to any Jit's counters (they come
    /// from any thread, and a Jit's counters are written only by the thread that runs it).
    std::atomic<u64> invalidation_requests{0};
    /// Bumped by every range invalidation: a block translated across one is translated again.
    std::atomic<u64> invalidations{0};
    std::atomic<bool> pending_clear{false};
    bool clear_is_full = false;  ///< The pending clear is for a full cache
    boost::icl::interval_set<u64> pending_ranges;
    /// Whether pending_ranges has any: read by lookups, which take no lock.
    std::atomic<bool> has_pending_ranges{false};
    /// The last range asked to be invalidated, and how many blocks the cache had emitted then (under `mutex`).
    std::optional<boost::icl::discrete_interval<u64>> last_range;
    u64 last_range_emitted = 0;
    /// Blocks emitted into the cache so far (under `mutex`).
    u64 emitted_blocks = 0;
    std::atomic<std::size_t> used_code_bytes{0};
    u64 counted_veneers = 0;  ///< Under `mutex`, as is the next
    u64 counted_unlinked_far_links = 0;
    std::mutex stats_mutex;
    AddressSpace::CompileStats counted;  ///< Under `stats_mutex`

private:
    void TryClear(UserConfig::Counters* counters) {
        std::unique_lock lock{mutex};
        if (pending_clear.load() && std::none_of(members.begin(), members.end(), [](const Member& member) { return member.running->load(); })) {
            ClearLocked(counters, clear_is_full);
        }
    }
};

std::shared_ptr<SharedCodeCache> MakeSharedCodeCache() {
#if !defined(__APPLE__) && (defined(DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT) || defined(__OpenBSD__))
    // Writing any block makes the whole code buffer non-executable (AddressSpace::UnprotectCodeMemory is an
    // mprotect there). On Apple the write permission of MAP_JIT memory is per thread.
    return nullptr;
#else
    return std::make_shared<SharedCodeCache>();
#endif
}

struct Jit::Impl final {
    Impl(Jit*, A64::UserConfig conf_)
            : conf(conf_)
            , cache(conf.shared_code_cache ? conf.shared_code_cache : std::make_shared<SharedCodeCache>()) {
        cache->Attach({&halt_reason, &running}, conf, &LookupBlockThunk);
        epoch = cache->epoch.load();
        InitJitStatePointers();
    }

    ~Impl() {
        cache->Detach({&halt_reason, &running});
    }

    HaltReason Run() {
        ASSERT(!is_executing);
        const CodePtr entry_point = Enter(current_state.GetLocationDescriptor());
        if (!entry_point) {
            return HaltedWhileWaiting();
        }
        is_executing = true;
        const HaltReason hr = cache->address_space->RunCode(entry_point, current_state, &halt_reason);
        is_executing = false;
        cache->Leave(running, conf.counters);
        UpdateCounters();
        return hr;
    }

    HaltReason Step() {
        ASSERT(!is_executing);
        const CodePtr entry_point = Enter(A64::LocationDescriptor{current_state.GetLocationDescriptor()}.SetSingleStepping(true));
        if (!entry_point) {
            return HaltedWhileWaiting();
        }
        is_executing = true;
        const HaltReason hr = cache->address_space->StepCode(entry_point, current_state, &halt_reason);
        is_executing = false;
        cache->Leave(running, conf.counters);
        UpdateCounters();
        return hr;
    }

    void ClearCache() {
        std::unique_lock lock{cache->mutex};
        cache->RequestClearLocked();
    }

    void InvalidateCacheRange(std::uint64_t start_address, std::size_t length) {
        std::unique_lock lock{cache->mutex};
        const auto range = boost::icl::discrete_interval<u64>::closed(start_address, start_address + length - 1);
        // A program invalidates a range on every core's Jit. On one cache that is the same request several
        // times over, and each would halt every Jit again. Nothing is left to drop or to halt for if the range
        // still waits to be applied (the Jits are halted and apply it before they run on), or if it was the
        // last one asked for and no block has been emitted since (so none can lie in it). A block being
        // translated right now may still have read the old code, so translations are told in any case.
        const u64 emitted = cache->emitted_blocks;
        if (boost::icl::contains(cache->pending_ranges, range) ||
            (cache->last_range && *cache->last_range == range && cache->last_range_emitted == emitted)) {
            cache->invalidations.fetch_add(1);
            return;
        }
        cache->last_range = range;
        cache->last_range_emitted = emitted;
        cache->pending_ranges.add(range);
        cache->has_pending_ranges.store(true, std::memory_order_release);
        cache->invalidations.fetch_add(1);
        cache->HaltAllLocked();
        cache->invalidation_requests.fetch_add(1, std::memory_order_relaxed);
    }

    void Reset() {
        current_state = {};
        InitJitStatePointers();
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&halt_reason, static_cast<u32>(hr));
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&halt_reason, ~static_cast<u32>(hr));
    }

    std::uint64_t PC() const {
        return current_state.pc;
    }

    void SetPC(std::uint64_t value) {
        current_state.pc = value;
    }

    std::uint64_t SP() const {
        return current_state.sp;
    }

    void SetSP(std::uint64_t value) {
        current_state.sp = value;
    }

    std::array<std::uint64_t, 31>& Regs() {
        return current_state.reg;
    }

    const std::array<std::uint64_t, 31>& Regs() const {
        return current_state.reg;
    }

    std::array<std::uint64_t, 64>& VecRegs() {
        return current_state.vec;
    }

    const std::array<std::uint64_t, 64>& VecRegs() const {
        return current_state.vec;
    }

    std::uint32_t Fpcr() const {
        return current_state.fpcr;
    }

    void SetFpcr(std::uint32_t value) {
        current_state.fpcr = value;
    }

    std::uint32_t Fpsr() const {
        return current_state.fpsr;
    }

    void SetFpsr(std::uint32_t value) {
        current_state.fpsr = value;
    }

    std::uint32_t Pstate() const {
        return current_state.cpsr_nzcv;
    }

    void SetPstate(std::uint32_t value) {
        current_state.cpsr_nzcv = value;
    }

    void ClearExclusiveState() {
        current_state.exclusive_state = false;
    }

    bool IsExecuting() const {
        return is_executing;
    }

    std::string Disassemble() const {
        return {};
    }

private:
    /// Blocks this Jit looked up, so the dispatcher takes no lock for them.
    struct LookedUpBlock {
        u64 descriptor = ~u64{0};
        CodePtr entry_point = nullptr;
        u32 slot_drops = 0;  ///< The cache's slot_drops of this slot when the block was looked up
    };

    /// What Run and Step return when the Jit was halted while it waited for a cache clear: the halt reasons,
    /// taken as the code's own exit takes them. No guest code ran.
    HaltReason HaltedWhileWaiting() {
        UpdateCounters();
        return static_cast<HaltReason>(Atomic::Exchange(&halt_reason, 0));
    }

    /// Waits out a full clear, applies invalidations and returns the block to enter. The Jit is
    /// marked running from here on. Returns nullptr, with the Jit not running, if it was halted for
    /// another reason while it waited for a clear.
    CodePtr Enter(IR::LocationDescriptor descriptor) {
        while (true) {
            // Cleared first: a clear or invalidation requested after this halts the Jit again.
            ClearHalt(HaltReason::CacheInvalidation);
            if (!cache->Enter(running, conf.counters, &halt_reason)) {
                return nullptr;
            }
            // A clear lets new code reuse memory this core may have fetched instructions from. The
            // thread that emits the new code invalidates the instruction cache for it, but every
            // other core must also discard what it already fetched before it runs that code. Other
            // Jits clear only while this one does not run (a Jit alone on its cache clears in its
            // own lookup and then emits and invalidates the code itself), so one barrier here
            // covers every clear made before it.
            if (const u64 clears = cache->clears.load(); clears != synchronized_clears) {
                synchronized_clears = clears;
                InstructionSynchronizationBarrier();
            }
            if (cache->invalidations.load() != applied_invalidations) {
                std::unique_lock lock{cache->mutex};
                cache->ApplyRangesLocked(&halt_reason);
                applied_invalidations = cache->invalidations.load();
            }
            const CodePtr entry_point = GetBlock(descriptor);
            if (entry_point != cache->address_space->ReturnFromRunCode()) {
                return entry_point;
            }
            // The cache is full and other Jits run its code: wait for the clear.
            cache->Leave(running, conf.counters);
        }
    }

    void InitJitStatePointers() {
        current_state.callbacks = std::bit_cast<u64>(conf.callbacks);
        current_state.user_config = std::bit_cast<u64>(&conf);
        current_state.jit_impl = std::bit_cast<u64>(this);
        current_state.tpidr_el0 = std::bit_cast<u64>(conf.tpidr_el0);
        current_state.tpidrro_el0 = std::bit_cast<u64>(conf.tpidrro_el0);
    }

    static CodePtr LookupBlockThunk(void* jit_impl, A64JitState& jit_state) {
        return static_cast<Jit::Impl*>(jit_impl)->GetBlock(jit_state.GetLocationDescriptor());
    }

    void ForgetLookedUpBlocks() {
        epoch = cache->epoch.load();
        std::fill(lookup_cache.begin(), lookup_cache.end(), LookedUpBlock{});
    }

    CodePtr GetBlock(IR::LocationDescriptor descriptor) {
        const std::size_t slot = LookupCacheIndex(descriptor.Value());
        LookedUpBlock& looked_up = lookup_cache[slot];
        const std::atomic<u32>& slot_drops = cache->slot_drops[slot];
        {
            const u64 now = cache->epoch.load(std::memory_order_acquire);
            if (now != epoch) {
                // Blocks were dropped. A link or return may still lead into one until this Jit
                // leaves the code (it has been halted), as before the invalidation.
                ForgetLookedUpBlocks();
            } else if (looked_up.descriptor == descriptor.Value() && looked_up.slot_drops == slot_drops.load(std::memory_order_acquire)) {
                return looked_up.entry_point;
            }
        }
        if (conf.counters) {
            ++conf.counters->block_lookups;
        }
        {
            // No lock: the block map is read lock-free (block_table.h). A block dropped or an invalidation
            // queued right after this lookup is handled as it was when the lookup held the lock and released it
            // just before: this Jit has been halted for an invalidation, and slot_drops, read before the lookup,
            // makes it look a dropped block up again.
            const u32 drops_before = slot_drops.load(std::memory_order_acquire);
            if (!cache->has_pending_ranges.load(std::memory_order_acquire)) {
                if (const CodePtr entry_point = cache->address_space->Get(descriptor)) {
                    if (cache->epoch.load() == epoch) {
                        looked_up = {descriptor.Value(), entry_point, drops_before};
                    }
                    return entry_point;
                }
            }
        }

        const auto begin = std::chrono::steady_clock::now();
        while (true) {
            // Translated without the lock; an invalidation meanwhile may have changed the code.
            const u64 invalidations = cache->invalidations.load();
            ir_block.Reset(descriptor);
            const auto get_code = [this](u64 vaddr) { return conf.callbacks->MemoryReadCode(vaddr); };
            A64::Translate(ir_block, A64::LocationDescriptor{descriptor}, get_code, {conf.define_unpredictable_behaviour, conf.wall_clock_cntpct});
            Optimization::Optimize(ir_block, conf, {});

            std::unique_lock lock{cache->mutex};
            cache->ApplyRangesLocked();
            if (const CodePtr entry_point = cache->address_space->Get(descriptor)) {
                // Another Jit emitted it meanwhile.
                return entry_point;
            }
            if (invalidations != cache->invalidations.load()) {
                continue;
            }

            if (cache->pending_clear.load() || !cache->address_space->PrepareSpace()) {
                cache->clear_is_full |= !cache->pending_clear.load();
                if (cache->members.size() > 1) {
                    // Other Jits may run the code: halt all, and clear once none runs.
                    cache->RequestClearLocked();
                    return cache->address_space->ReturnFromRunCode();
                }
                // Nothing else runs the code, and this Jit is in the dispatcher: return stack
                // buffer entries of the old generation no longer match.
                cache->ClearLocked(conf.counters, cache->clear_is_full);
                ForgetLookedUpBlocks();
                ASSERT(cache->address_space->PrepareSpace());
            }

            const CodePtr entry_point = cache->address_space->EmitBlock(std::move(ir_block));
            ++cache->emitted_blocks;
            cache->used_code_bytes.store(cache->address_space->GetUsedCodeBytes(), std::memory_order_relaxed);
            if (conf.counters) {
                const auto& stats = cache->address_space->GetCompileStats();
                conf.counters->far_link_veneers += stats.veneers - cache->counted_veneers;
                conf.counters->unlinked_far_links += stats.unlinked_far_links - cache->counted_unlinked_far_links;
                cache->counted_veneers = stats.veneers;
                cache->counted_unlinked_far_links = stats.unlinked_far_links;
            }
            if (cache->epoch.load() == epoch) {
                looked_up = {descriptor.Value(), entry_point, slot_drops.load(std::memory_order_acquire)};
            }
            if (conf.counters) {
                ++conf.counters->blocks_compiled;
                conf.counters->compile_ns += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin).count());
            }
            return entry_point;
        }
    }

    // What all Jits of the cache lost goes to the first Jit that runs after it; JITs on the same
    // host thread may share one Counters.
    void UpdateCounters() {
        if (!conf.counters) {
            return;
        }
        if (const u64 now = cache->drops.load(std::memory_order_acquire); now != counted_drops) {
            cache->TakeDroppedStats(*conf.counters);
            counted_drops = now;
        }
        // Faults that drop no block (the access was already marked) change no drop count.
        if (cache->fault_count.load(std::memory_order_relaxed) != 0) {
            conf.counters->fastmem_faults += cache->fault_count.exchange(0, std::memory_order_relaxed);
        }
        if (cache->invalidation_requests.load(std::memory_order_relaxed) != 0) {
            conf.counters->invalidation_requests += cache->invalidation_requests.exchange(0, std::memory_order_relaxed);
        }
        conf.counters->code_bytes = cache->used_code_bytes.load(std::memory_order_relaxed);
    }

    A64::UserConfig conf;
    A64JitState current_state{};
    std::shared_ptr<SharedCodeCache> cache;
    IR::Block ir_block{IR::LocationDescriptor{0}};
    std::vector<LookedUpBlock> lookup_cache = std::vector<LookedUpBlock>(lookup_cache_size);
    /// The cache's epoch `lookup_cache` is valid for.
    u64 epoch = 0;
    /// The cache's `drops` whose dropped blocks are counted.
    u64 counted_drops = 0;
    /// The cache's invalidations this Jit has seen applied.
    u64 applied_invalidations = 0;
    /// The cache's clears this Jit has executed an ISB after (none yet: one at the first entry).
    u64 synchronized_clears = ~u64{0};

    volatile u32 halt_reason = 0;

    bool is_executing = false;
    /// Whether this Jit runs code of the cache (SharedCodeCache::Enter).
    std::atomic<bool> running{false};
};

Jit::Jit(UserConfig conf)
        : impl{std::make_unique<Jit::Impl>(this, conf)} {
}

Jit::~Jit() = default;

HaltReason Jit::Run() {
    return impl->Run();
}

HaltReason Jit::Step() {
    return impl->Step();
}

void Jit::ClearCache() {
    impl->ClearCache();
}

void Jit::InvalidateCacheRange(std::uint64_t start_address, std::size_t length) {
    impl->InvalidateCacheRange(start_address, length);
}

void Jit::Reset() {
    impl->Reset();
}

void Jit::HaltExecution(HaltReason hr) {
    impl->HaltExecution(hr);
}

void Jit::ClearHalt(HaltReason hr) {
    impl->ClearHalt(hr);
}

std::uint64_t Jit::GetSP() const {
    return impl->SP();
}

void Jit::SetSP(std::uint64_t value) {
    impl->SetSP(value);
}

std::uint64_t Jit::GetPC() const {
    return impl->PC();
}

void Jit::SetPC(std::uint64_t value) {
    impl->SetPC(value);
}

std::uint64_t Jit::GetRegister(std::size_t index) const {
    return impl->Regs()[index];
}

void Jit::SetRegister(size_t index, std::uint64_t value) {
    impl->Regs()[index] = value;
}

std::array<std::uint64_t, 31> Jit::GetRegisters() const {
    return impl->Regs();
}

void Jit::SetRegisters(const std::array<std::uint64_t, 31>& value) {
    impl->Regs() = value;
}

Vector Jit::GetVector(std::size_t index) const {
    auto& vec = impl->VecRegs();
    return {vec[index * 2], vec[index * 2 + 1]};
}

void Jit::SetVector(std::size_t index, Vector value) {
    auto& vec = impl->VecRegs();
    vec[index * 2] = value[0];
    vec[index * 2 + 1] = value[1];
}

std::array<Vector, 32> Jit::GetVectors() const {
    std::array<Vector, 32> ret;
    std::memcpy(ret.data(), impl->VecRegs().data(), sizeof(ret));
    return ret;
}

void Jit::SetVectors(const std::array<Vector, 32>& value) {
    std::memcpy(impl->VecRegs().data(), value.data(), sizeof(value));
}

std::uint32_t Jit::GetFpcr() const {
    return impl->Fpcr();
}

void Jit::SetFpcr(std::uint32_t value) {
    impl->SetFpcr(value);
}

std::uint32_t Jit::GetFpsr() const {
    return impl->Fpsr();
}

void Jit::SetFpsr(std::uint32_t value) {
    impl->SetFpsr(value);
}

std::uint32_t Jit::GetPstate() const {
    return impl->Pstate();
}

void Jit::SetPstate(std::uint32_t value) {
    impl->SetPstate(value);
}

void Jit::ClearExclusiveState() {
    impl->ClearExclusiveState();
}

bool Jit::IsExecuting() const {
    return impl->IsExecuting();
}

std::string Jit::Disassemble() const {
    return impl->Disassemble();
}

}  // namespace Dynarmic::A64
