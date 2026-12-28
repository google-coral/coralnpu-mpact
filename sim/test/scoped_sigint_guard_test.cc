// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "sim/scoped_sigint_guard.h"

#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <thread>  // NOLINT(build/c++11): exported binary cannot depend on internal thread library.

#include "googletest/include/gtest/gtest.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"

namespace {

using ::coralnpu::sim::ScopedSigintGuard;
using ::coralnpu::sim::internal::DefaultSigintSyscalls;
using ::coralnpu::sim::internal::MakeScopedSigintGuardForTesting;
using ::coralnpu::sim::internal::SigintSyscalls;
using ::testing::AssertionFailure;
using ::testing::AssertionResult;
using ::testing::AssertionSuccess;
using ::testing::TestParamInfo;
using ::testing::Values;

constexpr absl::Duration kSignalWaitTimeout = absl::Seconds(5);

// Updated directly inside a real SIGINT handler, so kept async-signal-safe.
volatile sig_atomic_t g_previous_handler_calls = 0;

struct HookState {
  std::atomic<bool> inject_eintr{false};
  std::atomic<int> eintr_calls{0};
  std::atomic<absl::Notification*> read_error_notification{nullptr};
  std::atomic<int> recorded_read_fd{-1};
  std::atomic<int> recorded_write_fd{-1};
  std::atomic<int> null_callback_reads{0};
  std::atomic<absl::Notification*> second_read_notification{nullptr};
  std::atomic<int> sigint_blocked_in_sigaction{-1};
  std::atomic<int> sigint_blocked_in_watcher{-1};
  std::atomic<void (*)(int)> captured_sigint_handler{nullptr};
  std::atomic<absl::Notification*> write_entered{nullptr};
  std::atomic<absl::Notification*> allow_write{nullptr};
  std::atomic<absl::Notification*> sigaction_restored{nullptr};
  std::atomic<absl::Notification*> sigaction_entered{nullptr};
  std::atomic<absl::Notification*> allow_sigaction_fail{nullptr};
  std::atomic<bool> fail_signal_write_eagain{false};
  std::atomic<int> failed_signal_write_calls{0};
  std::atomic<int> write_calls{0};
  std::atomic<int> write_fd_open_during_teardown{-1};
  std::atomic<ssize_t> write_result_during_teardown{-1};
  std::atomic<absl::Notification*> watcher_read_entered{nullptr};
  std::atomic<int> deferred_interrupt_reads{0};
  std::atomic<bool> observed_interrupt_before_shutdown{false};
};

std::atomic<HookState*> g_active_hooks{nullptr};

HookState* ActiveHooks() {
  return g_active_hooks.load(std::memory_order_acquire);
}

struct JoinedThread {
  ~JoinedThread() {
    if (thread.joinable()) {
      thread.join();
    }
  }
  std::thread thread;
};

struct NotifyOnce {
  explicit NotifyOnce(absl::Notification* target = nullptr)
      : notification(target) {}
  void Notify() {
    if (!notified && notification != nullptr) {
      notified = true;
      notification->Notify();
    }
  }
  absl::Notification* notification = nullptr;
  bool notified = false;
};

void PreviousTestSigintHandler(int /*sig*/) {
  g_previous_handler_calls = g_previous_handler_calls + 1;
}

// Installs `PreviousTestSigintHandler` for the current scope, resets
// `g_previous_handler_calls`, and restores the original SIGINT action on exit.
class ScopedPreviousSigintHandler {
 public:
  ScopedPreviousSigintHandler() {
    g_previous_handler_calls = 0;
    sigaction(SIGINT, nullptr, &original_action_);
    struct sigaction test_action{};
    test_action.sa_handler = &PreviousTestSigintHandler;
    sigemptyset(&test_action.sa_mask);
    installed_ = sigaction(SIGINT, &test_action, nullptr) == 0;
  }

  ScopedPreviousSigintHandler(const ScopedPreviousSigintHandler&) = delete;
  ScopedPreviousSigintHandler& operator=(const ScopedPreviousSigintHandler&) =
      delete;

  ~ScopedPreviousSigintHandler() {
    sigaction(SIGINT, &original_action_, nullptr);
  }

  bool installed() const { return installed_; }

 private:
  struct sigaction original_action_{};
  bool installed_ = false;
};

AssertionResult IsFdOpen(int fd) {
  if (fd < 0) {
    return AssertionFailure() << "expected non-negative fd, got " << fd;
  }
  errno = 0;
  if (::fcntl(fd, F_GETFD) < 0) {
    return AssertionFailure()
           << "expected fd " << fd << " to be open, got errno " << errno;
  }
  return AssertionSuccess();
}

AssertionResult HasFdFlag(int fd, int get_cmd, int expected_flag) {
  if (fd < 0) {
    return AssertionFailure() << "expected non-negative fd, got " << fd;
  }
  errno = 0;
  const int flags = ::fcntl(fd, get_cmd);
  if (flags < 0) {
    return AssertionFailure() << "fcntl(" << fd << ", " << get_cmd
                              << ") failed with errno " << errno;
  }
  if ((flags & expected_flag) == 0) {
    return AssertionFailure() << "expected flag " << expected_flag << " on fd "
                              << fd << ", got flags " << flags;
  }
  return AssertionSuccess();
}

AssertionResult IsFdClosed(int fd) {
  if (fd < 0) {
    return AssertionFailure() << "expected non-negative fd, got " << fd;
  }
  errno = 0;
  const int rc = ::fcntl(fd, F_GETFD);
  const int err = errno;
  if (rc != -1) {
    return AssertionFailure()
           << "expected fd " << fd << " to be closed, but fcntl(F_GETFD) "
           << "returned " << rc;
  }
  if (err != EBADF) {
    return AssertionFailure()
           << "expected errno EBADF (" << EBADF << ") for closed fd " << fd
           << ", got errno " << err;
  }
  return AssertionSuccess();
}

// Secondary post-check asserting the process-wide SIGINT guard slot was cleanly
// released and still delivers signals.
AssertionResult ProcessAcceptsNewSigintGuard() {
  absl::Notification halted;
  ScopedSigintGuard guard([&halted]() { halted.Notify(); });
  if (raise(SIGINT) != 0) {
    return AssertionFailure() << "raise(SIGINT) failed with errno " << errno;
  }
  if (!halted.WaitForNotificationWithTimeout(kSignalWaitTimeout)) {
    return AssertionFailure()
           << "ScopedSigintGuard callback was not invoked within "
           << kSignalWaitTimeout;
  }
  return AssertionSuccess();
}

int RecordPipeFds(int fds[2]) {
  const int rc = ::pipe(fds);
  if (HookState* hooks = ActiveHooks(); rc == 0 && hooks != nullptr) {
    hooks->recorded_read_fd.store(fds[0], std::memory_order_release);
    hooks->recorded_write_fd.store(fds[1], std::memory_order_release);
  }
  return rc;
}

int FailPipe(int /*fds*/[2]) {
  errno = EMFILE;
  return -1;
}

int FailFcntlGet(int /*fd*/, int /*cmd*/) {
  errno = EBADF;
  return -1;
}

int FailFcntlSetFl(int fd, int cmd, int arg) {
  if (cmd == F_SETFL) {
    errno = EINVAL;
    return -1;
  }
  return ::fcntl(fd, cmd, arg);
}

int FailSigaction(int /*signum*/, const struct sigaction* /*act*/,
                  struct sigaction* /*oldact*/) {
  errno = EINVAL;
  return -1;
}

ssize_t InjectSingleEintrRead(int fd, void* buf, size_t count) {
  if (HookState* hooks = ActiveHooks();
      hooks != nullptr &&
      hooks->inject_eintr.exchange(false, std::memory_order_acq_rel)) {
    hooks->eintr_calls.fetch_add(1, std::memory_order_relaxed);
    errno = EINTR;
    return -1;
  }
  return ::read(fd, buf, count);
}

ssize_t ReadFailsWithEio(int /*fd*/, void* /*buf*/, size_t /*count*/) {
  if (HookState* hooks = ActiveHooks(); hooks != nullptr) {
    if (absl::Notification* done = hooks->read_error_notification.exchange(
            nullptr, std::memory_order_acq_rel);
        done != nullptr) {
      done->Notify();
    }
  }
  errno = EIO;
  return -1;
}

ssize_t NotifyOnSecondRead(int fd, void* buf, size_t count) {
  if (HookState* hooks = ActiveHooks(); hooks != nullptr) {
    const int call =
        hooks->null_callback_reads.fetch_add(1, std::memory_order_acq_rel);
    if (call == 1) {
      if (absl::Notification* done = hooks->second_read_notification.exchange(
              nullptr, std::memory_order_acq_rel);
          done != nullptr) {
        done->Notify();
      }
    }
  }
  return ::read(fd, buf, count);
}

int InspectSigactionMask(int signum, const struct sigaction* act,
                         struct sigaction* oldact) {
  if (HookState* hooks = ActiveHooks(); hooks != nullptr) {
    sigset_t mask{};
    if (pthread_sigmask(SIG_SETMASK, nullptr, &mask) == 0) {
      hooks->sigint_blocked_in_sigaction.store(sigismember(&mask, SIGINT),
                                               std::memory_order_release);
    }
  }
  return ::sigaction(signum, act, oldact);
}

ssize_t InspectWatcherReadMask(int fd, void* buf, size_t count) {
  if (HookState* hooks = ActiveHooks(); hooks != nullptr) {
    sigset_t mask{};
    if (pthread_sigmask(SIG_SETMASK, nullptr, &mask) == 0) {
      hooks->sigint_blocked_in_watcher.store(sigismember(&mask, SIGINT),
                                             std::memory_order_release);
    }
  }
  return ::read(fd, buf, count);
}

int CaptureHandlerSigaction(int signum, const struct sigaction* act,
                            struct sigaction* oldact) {
  HookState* hooks = ActiveHooks();
  if (hooks != nullptr && oldact != nullptr && act != nullptr) {
    hooks->captured_sigint_handler.store(act->sa_handler,
                                         std::memory_order_release);
  }
  const int rc = ::sigaction(signum, act, oldact);
  if (hooks != nullptr && oldact == nullptr) {
    if (absl::Notification* restored = hooks->sigaction_restored.exchange(
            nullptr, std::memory_order_acq_rel);
        restored != nullptr) {
      restored->Notify();
    }
  }
  return rc;
}

int CaptureHandlerSigactionAndFail(int /*signum*/, const struct sigaction* act,
                                   struct sigaction* oldact) {
  if (HookState* hooks = ActiveHooks();
      hooks != nullptr && oldact != nullptr && act != nullptr) {
    hooks->captured_sigint_handler.store(act->sa_handler,
                                         std::memory_order_release);
    if (absl::Notification* entered = hooks->sigaction_entered.exchange(
            nullptr, std::memory_order_acq_rel);
        entered != nullptr) {
      entered->Notify();
    }
    if (absl::Notification* allow = hooks->allow_sigaction_fail.exchange(
            nullptr, std::memory_order_acq_rel);
        allow != nullptr) {
      if (!allow->WaitForNotificationWithTimeout(kSignalWaitTimeout)) {
        errno = ETIMEDOUT;
        return -1;
      }
    }
  }
  errno = EINVAL;
  return -1;
}

ssize_t FailWriteWithEagain(int fd, const void* buf, size_t count) {
  if (HookState* hooks = ActiveHooks();
      hooks != nullptr && hooks->fail_signal_write_eagain.exchange(
                              false, std::memory_order_acq_rel)) {
    hooks->failed_signal_write_calls.fetch_add(1, std::memory_order_acq_rel);
    errno = EAGAIN;
    return -1;
  }
  return ::write(fd, buf, count);
}

ssize_t PauseInSignalWrite(int fd, const void* buf, size_t count) {
  HookState* hooks = ActiveHooks();
  if (hooks == nullptr) {
    return ::write(fd, buf, count);
  }
  hooks->write_calls.fetch_add(1, std::memory_order_acq_rel);
  if (absl::Notification* entered =
          hooks->write_entered.exchange(nullptr, std::memory_order_acq_rel);
      entered != nullptr) {
    entered->Notify();
  }
  if (absl::Notification* allow =
          hooks->allow_write.exchange(nullptr, std::memory_order_acq_rel);
      allow != nullptr) {
    if (!allow->WaitForNotificationWithTimeout(kSignalWaitTimeout)) {
      errno = ETIMEDOUT;
      return -1;
    }
  }
  hooks->write_fd_open_during_teardown.store(::fcntl(fd, F_GETFD) >= 0 ? 1 : 0,
                                             std::memory_order_release);
  const ssize_t rc = ::write(fd, buf, count);
  hooks->write_result_during_teardown.store(rc, std::memory_order_release);
  return rc;
}

// Notifies `hooks->watcher_read_entered` on the watcher thread's first read,
// holds back any non-zero interrupt byte until `ShutdownWatcher()` writes the
// `0` shutdown byte, and then returns the interrupt byte so the watcher
// observes it after `stop_requested_` is set.
ssize_t DeferInterruptByteUntilShutdownRead(int fd, void* buf, size_t count) {
  HookState* hooks = ActiveHooks();
  if (hooks == nullptr || hooks->deferred_interrupt_reads.fetch_add(
                              1, std::memory_order_acq_rel) != 0) {
    return ::read(fd, buf, count);
  }
  if (absl::Notification* entered = hooks->watcher_read_entered.exchange(
          nullptr, std::memory_order_acq_rel);
      entered != nullptr) {
    entered->Notify();
  }
  if (count == 0 || buf == nullptr) {
    return 0;
  }
  bool saw_interrupt = false;
  char interrupt_byte = 0;
  while (true) {
    char next_byte = 0;
    const ssize_t rc = ::read(fd, &next_byte, 1);
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      return rc;
    }
    if (rc == 0) {
      return 0;
    }
    if (next_byte == 0) {
      if (saw_interrupt) {
        hooks->observed_interrupt_before_shutdown.store(
            true, std::memory_order_release);
        *static_cast<char*>(buf) = interrupt_byte;
      } else {
        *static_cast<char*>(buf) = 0;
      }
      return 1;
    }
    interrupt_byte = next_byte;
    saw_interrupt = true;
  }
}

// Manages synchronization gates and RAII unblock/join ordering for tests that
// pause an in-flight `SimSigintHandler` call during guard teardown/rollback.
class InFlightHandlerHarness {
 public:
  using SignalHandlerFn = void (*)(int);

  explicit InFlightHandlerHarness(HookState* hooks)
      : hooks_(hooks),
        allow_write_gate_(&allow_write_),
        allow_sigaction_fail_gate_(&allow_sigaction_fail_),
        destroy_gate_(&allow_destroy_) {
    hooks_->recorded_read_fd.store(-1, std::memory_order_release);
    hooks_->recorded_write_fd.store(-1, std::memory_order_release);
    hooks_->captured_sigint_handler.store(nullptr, std::memory_order_release);
    hooks_->write_entered.store(&write_entered_, std::memory_order_release);
    hooks_->allow_write.store(&allow_write_, std::memory_order_release);
    hooks_->sigaction_restored.store(&sigaction_restored_,
                                     std::memory_order_release);
    hooks_->sigaction_entered.store(&sigaction_entered_,
                                    std::memory_order_release);
    hooks_->allow_sigaction_fail.store(&allow_sigaction_fail_,
                                       std::memory_order_release);
  }

  InFlightHandlerHarness(const InFlightHandlerHarness&) = delete;
  InFlightHandlerHarness& operator=(const InFlightHandlerHarness&) = delete;

  ~InFlightHandlerHarness() {
    allow_sigaction_fail_gate_.Notify();
    destroy_gate_.Notify();
    allow_write_gate_.Notify();
    // Join both worker threads before clearing `hooks_` pointers or destroying
    // any `absl::Notification` members.
    if (handler_thread_.thread.joinable()) {
      handler_thread_.thread.join();
    }
    if (guard_thread_.thread.joinable()) {
      guard_thread_.thread.join();
    }
    hooks_->write_entered.store(nullptr, std::memory_order_release);
    hooks_->allow_write.store(nullptr, std::memory_order_release);
    hooks_->sigaction_restored.store(nullptr, std::memory_order_release);
    hooks_->sigaction_entered.store(nullptr, std::memory_order_release);
    hooks_->allow_sigaction_fail.store(nullptr, std::memory_order_release);
  }

  AssertionResult StartGuardAndPauseInHandler(bool fail_sigaction) {
    const SigintSyscalls syscalls = Syscalls(fail_sigaction);
    guard_thread_.thread = std::thread([this, fail_sigaction, syscalls]() {
      if (fail_sigaction) {
        ScopedSigintGuard failed_guard =
            MakeScopedSigintGuardForTesting([]() {}, syscalls);
      } else {
        ScopedSigintGuard sigint_guard =
            MakeScopedSigintGuardForTesting([]() {}, syscalls);
        guard_ready_.Notify();
        (void)allow_destroy_.WaitForNotificationWithTimeout(kSignalWaitTimeout);
      }
      guard_exited_.Notify();
    });

    absl::Notification& ready_notification =
        fail_sigaction ? sigaction_entered_ : guard_ready_;
    if (!ready_notification.WaitForNotificationWithTimeout(
            kSignalWaitTimeout)) {
      return AssertionFailure()
             << "timed out waiting for guard setup (fail_sigaction="
             << fail_sigaction << ")";
    }

    read_fd_ = hooks_->recorded_read_fd.load(std::memory_order_acquire);
    write_fd_ = hooks_->recorded_write_fd.load(std::memory_order_acquire);
    if (const AssertionResult read_open = IsFdOpen(read_fd_); !read_open) {
      return AssertionFailure() << "after guard setup, read fd check failed: "
                                << read_open.message();
    }
    if (const AssertionResult write_open = IsFdOpen(write_fd_); !write_open) {
      return AssertionFailure() << "after guard setup, write fd check failed: "
                                << write_open.message();
    }

    captured_handler_ =
        hooks_->captured_sigint_handler.load(std::memory_order_acquire);
    if (captured_handler_ == nullptr) {
      return AssertionFailure()
             << "expected SIGINT handler to be captured after guard setup";
    }

    if (!LaunchHandlerAndWaitForWrite(captured_handler_)) {
      return AssertionFailure()
             << "timed out waiting for signal handler to enter write()";
    }
    return AssertionSuccess();
  }

  void TriggerDestroy() { destroy_gate_.Notify(); }

  bool WaitForSigactionRestore() {
    return sigaction_restored_.WaitForNotificationWithTimeout(
        kSignalWaitTimeout);
  }

  void AllowSigactionFailure() { allow_sigaction_fail_gate_.Notify(); }

  void UnblockWriteAndJoinHandler() {
    allow_write_gate_.Notify();
    if (handler_thread_.thread.joinable()) {
      handler_thread_.thread.join();
    }
  }

  bool WaitForGuardExit(absl::Duration timeout = kSignalWaitTimeout) {
    return guard_exited_.WaitForNotificationWithTimeout(timeout);
  }

  AssertionResult WaitForGuardExitAndJoin() {
    if (!guard_exited_.WaitForNotificationWithTimeout(kSignalWaitTimeout)) {
      return AssertionFailure()
             << "timed out waiting for ScopedSigintGuard thread to exit";
    }
    if (guard_thread_.thread.joinable()) {
      guard_thread_.thread.join();
    }
    return AssertionSuccess();
  }

  int read_fd() const { return read_fd_; }
  int write_fd() const { return write_fd_; }
  SignalHandlerFn captured_handler() const { return captured_handler_; }

 private:
  SigintSyscalls Syscalls(bool fail_sigaction) const {
    SigintSyscalls syscalls = DefaultSigintSyscalls();
    syscalls.pipe = &RecordPipeFds;
    syscalls.write = &PauseInSignalWrite;
    syscalls.sigaction = fail_sigaction ? &CaptureHandlerSigactionAndFail
                                        : &CaptureHandlerSigaction;
    return syscalls;
  }

  bool LaunchHandlerAndWaitForWrite(SignalHandlerFn handler) {
    handler_thread_.thread = std::thread([handler]() { handler(SIGINT); });
    return write_entered_.WaitForNotificationWithTimeout(kSignalWaitTimeout);
  }

  HookState* hooks_;
  absl::Notification write_entered_;
  absl::Notification allow_write_;
  absl::Notification sigaction_entered_;
  absl::Notification allow_sigaction_fail_;
  absl::Notification sigaction_restored_;
  absl::Notification guard_ready_;
  absl::Notification allow_destroy_;
  absl::Notification guard_exited_;
  NotifyOnce allow_write_gate_;
  NotifyOnce allow_sigaction_fail_gate_;
  NotifyOnce destroy_gate_;
  JoinedThread handler_thread_;
  JoinedThread guard_thread_;
  int read_fd_ = -1;
  int write_fd_ = -1;
  SignalHandlerFn captured_handler_ = nullptr;
};

class ScopedSigintGuardTest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_active_hooks.store(&hooks_, std::memory_order_release);
  }

  void TearDown() override {
    g_active_hooks.store(nullptr, std::memory_order_release);
  }

  SigintSyscalls PipeRecordingSyscalls() {
    hooks_.recorded_read_fd.store(-1, std::memory_order_release);
    hooks_.recorded_write_fd.store(-1, std::memory_order_release);
    SigintSyscalls syscalls = DefaultSigintSyscalls();
    syscalls.pipe = &RecordPipeFds;
    return syscalls;
  }

  AssertionResult RecordedPipeFdsClosed() const {
    const AssertionResult read_closed =
        IsFdClosed(hooks_.recorded_read_fd.load(std::memory_order_acquire));
    if (!read_closed) {
      return AssertionFailure()
             << "recorded read fd: " << read_closed.message();
    }
    const AssertionResult write_closed =
        IsFdClosed(hooks_.recorded_write_fd.load(std::memory_order_acquire));
    if (!write_closed) {
      return AssertionFailure()
             << "recorded write fd: " << write_closed.message();
    }
    return AssertionSuccess();
  }

  AssertionResult IsConcurrentGuardRejected() {
    ScopedSigintGuard concurrent_guard =
        MakeScopedSigintGuardForTesting([]() {}, PipeRecordingSyscalls());
    return RecordedPipeFdsClosed();
  }

  HookState hooks_;
};

struct InitFailureCase {
  const char* name;
  void (*configure)(SigintSyscalls* syscalls);
};

class ScopedSigintGuardEarlyInitFailureTest
    : public ScopedSigintGuardTest,
      public ::testing::WithParamInterface<InitFailureCase> {};

class ScopedSigintGuardPartialInitFailureTest
    : public ScopedSigintGuardTest,
      public ::testing::WithParamInterface<InitFailureCase> {};

TEST_F(ScopedSigintGuardTest, InvokesCallbackOnSigint) {
  absl::Notification halted;
  ScopedSigintGuard sigint_guard([&halted]() { halted.Notify(); });

  ASSERT_EQ(raise(SIGINT), 0);
  EXPECT_TRUE(halted.WaitForNotificationWithTimeout(kSignalWaitTimeout));
}

TEST_F(ScopedSigintGuardTest, HandlesRepeatedSignalsInScope) {
  std::array<absl::Notification, 2> signals;
  std::atomic<int> call_count{0};
  ScopedSigintGuard sigint_guard([&signals, &call_count]() {
    const int index = call_count.fetch_add(1, std::memory_order_acq_rel);
    if (index < static_cast<int>(signals.size())) {
      signals[index].Notify();
    }
  });

  ASSERT_EQ(raise(SIGINT), 0);
  ASSERT_TRUE(signals[0].WaitForNotificationWithTimeout(kSignalWaitTimeout));
  ASSERT_EQ(raise(SIGINT), 0);
  EXPECT_TRUE(signals[1].WaitForNotificationWithTimeout(kSignalWaitTimeout));
  EXPECT_EQ(call_count.load(std::memory_order_acquire), 2);
}

TEST_F(ScopedSigintGuardTest, RejectsConcurrentGuardWithoutDisruptingFirst) {
  std::array<absl::Notification, 2> first_signals;
  std::atomic<int> first_count{0};
  ScopedSigintGuard first_guard([&first_signals, &first_count]() {
    const int index = first_count.fetch_add(1, std::memory_order_acq_rel);
    if (index < static_cast<int>(first_signals.size())) {
      first_signals[index].Notify();
    }
  });

  std::atomic<int> second_count{0};
  {
    ScopedSigintGuard second_guard = MakeScopedSigintGuardForTesting(
        [&second_count]() {
          second_count.fetch_add(1, std::memory_order_relaxed);
        },
        PipeRecordingSyscalls());
    EXPECT_TRUE(RecordedPipeFdsClosed());

    ASSERT_EQ(raise(SIGINT), 0);
    ASSERT_TRUE(
        first_signals[0].WaitForNotificationWithTimeout(kSignalWaitTimeout));
  }

  ASSERT_EQ(raise(SIGINT), 0);
  EXPECT_TRUE(
      first_signals[1].WaitForNotificationWithTimeout(kSignalWaitTimeout));
  EXPECT_EQ(first_count.load(std::memory_order_acquire), 2);
  EXPECT_EQ(second_count.load(std::memory_order_acquire), 0);
}

TEST_F(ScopedSigintGuardTest, RestoresPreviousHandlerOnDestruction) {
  ScopedPreviousSigintHandler previous_handler;
  ASSERT_TRUE(previous_handler.installed());

  {
    absl::Notification halted;
    ScopedSigintGuard sigint_guard([&halted]() { halted.Notify(); });
    ASSERT_EQ(raise(SIGINT), 0);
    EXPECT_TRUE(halted.WaitForNotificationWithTimeout(kSignalWaitTimeout));
    EXPECT_EQ(g_previous_handler_calls, 0);
  }

  ASSERT_EQ(raise(SIGINT), 0);
  EXPECT_EQ(g_previous_handler_calls, 1);
}

TEST_P(ScopedSigintGuardEarlyInitFailureTest, HandlesFailureGracefully) {
  SigintSyscalls syscalls = DefaultSigintSyscalls();
  GetParam().configure(&syscalls);

  {
    std::atomic<int> failed_guard_calls{0};
    ScopedSigintGuard failed_guard = MakeScopedSigintGuardForTesting(
        [&failed_guard_calls]() {
          failed_guard_calls.fetch_add(1, std::memory_order_relaxed);
        },
        syscalls);
    EXPECT_EQ(failed_guard_calls.load(std::memory_order_relaxed), 0);
  }

  EXPECT_TRUE(ProcessAcceptsNewSigintGuard());
}

INSTANTIATE_TEST_SUITE_P(
    EarlyInitFailures, ScopedSigintGuardEarlyInitFailureTest,
    Values(InitFailureCase{"PipeCreationFails",
                           [](SigintSyscalls* s) { s->pipe = &FailPipe; }},
           InitFailureCase{
               "PipeGetFlagFails",
               [](SigintSyscalls* s) { s->fcntl_get = &FailFcntlGet; }}),
    [](const TestParamInfo<InitFailureCase>& info) { return info.param.name; });

TEST_P(ScopedSigintGuardPartialInitFailureTest, HandlesFailureGracefully) {
  ScopedPreviousSigintHandler previous_handler;
  ASSERT_TRUE(previous_handler.installed());

  SigintSyscalls syscalls = PipeRecordingSyscalls();
  GetParam().configure(&syscalls);

  {
    std::atomic<int> failed_guard_calls{0};
    ScopedSigintGuard failed_guard = MakeScopedSigintGuardForTesting(
        [&failed_guard_calls]() {
          failed_guard_calls.fetch_add(1, std::memory_order_relaxed);
        },
        syscalls);
    EXPECT_TRUE(
        IsFdClosed(hooks_.recorded_read_fd.load(std::memory_order_acquire)));
    EXPECT_TRUE(
        IsFdClosed(hooks_.recorded_write_fd.load(std::memory_order_acquire)));
    ASSERT_EQ(raise(SIGINT), 0);
    EXPECT_EQ(g_previous_handler_calls, 1);
    EXPECT_EQ(failed_guard_calls.load(std::memory_order_relaxed), 0);
  }

  EXPECT_TRUE(ProcessAcceptsNewSigintGuard());
}

INSTANTIATE_TEST_SUITE_P(
    PartialInitFailures, ScopedSigintGuardPartialInitFailureTest,
    Values(InitFailureCase{"PipeSetFlagFails",
                           [](SigintSyscalls* s) {
                             s->fcntl_set = &FailFcntlSetFl;
                           }},
           InitFailureCase{
               "SigactionFails",
               [](SigintSyscalls* s) { s->sigaction = &FailSigaction; }}),
    [](const TestParamInfo<InitFailureCase>& info) { return info.param.name; });

TEST_F(ScopedSigintGuardTest, RetriesWatcherReadAfterEintr) {
  hooks_.inject_eintr.store(true, std::memory_order_release);

  SigintSyscalls syscalls = DefaultSigintSyscalls();
  syscalls.read = &InjectSingleEintrRead;

  absl::Notification halted;
  ScopedSigintGuard sigint_guard = MakeScopedSigintGuardForTesting(
      [&halted]() { halted.Notify(); }, syscalls);

  ASSERT_EQ(raise(SIGINT), 0);
  EXPECT_TRUE(halted.WaitForNotificationWithTimeout(kSignalWaitTimeout));
  EXPECT_EQ(hooks_.eintr_calls.load(std::memory_order_acquire), 1);
}

TEST_F(ScopedSigintGuardTest, StopsWatcherOnNonEintrReadError) {
  absl::Notification read_failed;
  hooks_.read_error_notification.store(&read_failed, std::memory_order_release);

  SigintSyscalls syscalls = DefaultSigintSyscalls();
  syscalls.read = &ReadFailsWithEio;

  {
    std::atomic<int> error_guard_calls{0};
    ScopedSigintGuard error_guard = MakeScopedSigintGuardForTesting(
        [&error_guard_calls]() {
          error_guard_calls.fetch_add(1, std::memory_order_relaxed);
        },
        syscalls);
    ASSERT_TRUE(read_failed.WaitForNotificationWithTimeout(kSignalWaitTimeout));
    EXPECT_EQ(error_guard_calls.load(std::memory_order_relaxed), 0);
  }

  EXPECT_TRUE(ProcessAcceptsNewSigintGuard());
}

TEST_F(ScopedSigintGuardTest, ClosesPipeFileDescriptorsOnDestruction) {
  int read_fd = -1;
  int write_fd = -1;
  {
    absl::Notification halted;
    ScopedSigintGuard sigint_guard = MakeScopedSigintGuardForTesting(
        [&halted]() { halted.Notify(); }, PipeRecordingSyscalls());
    read_fd = hooks_.recorded_read_fd.load(std::memory_order_acquire);
    write_fd = hooks_.recorded_write_fd.load(std::memory_order_acquire);
    EXPECT_TRUE(HasFdFlag(read_fd, F_GETFD, FD_CLOEXEC));
    EXPECT_TRUE(HasFdFlag(write_fd, F_GETFD, FD_CLOEXEC));
    EXPECT_TRUE(HasFdFlag(write_fd, F_GETFL, O_NONBLOCK));

    ASSERT_EQ(raise(SIGINT), 0);
    EXPECT_TRUE(halted.WaitForNotificationWithTimeout(kSignalWaitTimeout));
  }

  EXPECT_TRUE(IsFdClosed(read_fd));
  EXPECT_TRUE(IsFdClosed(write_fd));
}

TEST_F(ScopedSigintGuardTest, IgnoresNullCallbackOnSigint) {
  absl::Notification processed_sigint;
  hooks_.second_read_notification.store(&processed_sigint,
                                        std::memory_order_release);

  SigintSyscalls syscalls = DefaultSigintSyscalls();
  syscalls.read = &NotifyOnSecondRead;

  ScopedSigintGuard sigint_guard =
      MakeScopedSigintGuardForTesting(nullptr, syscalls);
  ASSERT_EQ(raise(SIGINT), 0);
  EXPECT_TRUE(
      processed_sigint.WaitForNotificationWithTimeout(kSignalWaitTimeout));
}

TEST_F(ScopedSigintGuardTest, BlocksSigintDuringGuardSetupAndOnWatcherThread) {
  sigset_t initial_mask{};
  ASSERT_EQ(pthread_sigmask(SIG_SETMASK, nullptr, &initial_mask), 0);
  ASSERT_EQ(sigismember(&initial_mask, SIGINT), 0);

  SigintSyscalls syscalls = DefaultSigintSyscalls();
  syscalls.sigaction = &InspectSigactionMask;
  syscalls.read = &InspectWatcherReadMask;

  absl::Notification halted;
  ScopedSigintGuard sigint_guard = MakeScopedSigintGuardForTesting(
      [&halted]() { halted.Notify(); }, syscalls);
  EXPECT_EQ(hooks_.sigint_blocked_in_sigaction.load(std::memory_order_acquire),
            1);

  ASSERT_EQ(raise(SIGINT), 0);
  EXPECT_TRUE(halted.WaitForNotificationWithTimeout(kSignalWaitTimeout));
  EXPECT_EQ(hooks_.sigint_blocked_in_watcher.load(std::memory_order_acquire),
            1);
}

TEST_F(ScopedSigintGuardTest, WaitsForInFlightHandlerBeforeClosingWriteFd) {
  InFlightHandlerHarness harness(&hooks_);
  ASSERT_TRUE(harness.StartGuardAndPauseInHandler(/*fail_sigaction=*/false));

  harness.TriggerDestroy();
  ASSERT_TRUE(harness.WaitForSigactionRestore());

  // Destructor must keep draining and keep FDs open until the handler exits.
  EXPECT_FALSE(harness.WaitForGuardExit(absl::Milliseconds(50)));
  EXPECT_TRUE(IsFdOpen(harness.read_fd()));
  EXPECT_TRUE(IsFdOpen(harness.write_fd()));

  // Late handler invocations during teardown see shutting-down FD state (< 0)
  // and do not write again.
  harness.captured_handler()(SIGINT);
  EXPECT_EQ(hooks_.write_calls.load(std::memory_order_acquire), 1);

  // Concurrent guard construction remains rejected until teardown completes.
  EXPECT_TRUE(IsConcurrentGuardRejected());

  harness.UnblockWriteAndJoinHandler();
  ASSERT_TRUE(harness.WaitForGuardExitAndJoin());

  EXPECT_EQ(
      hooks_.write_fd_open_during_teardown.load(std::memory_order_acquire), 1);
  EXPECT_EQ(hooks_.write_result_during_teardown.load(std::memory_order_acquire),
            1);
  EXPECT_TRUE(IsFdClosed(harness.read_fd()));
  EXPECT_TRUE(IsFdClosed(harness.write_fd()));
  EXPECT_TRUE(ProcessAcceptsNewSigintGuard());
}

TEST_F(ScopedSigintGuardTest,
       WaitsForInFlightHandlerBeforeClosingWriteFdOnSigactionFailure) {
  ScopedPreviousSigintHandler previous_handler;
  ASSERT_TRUE(previous_handler.installed());

  InFlightHandlerHarness harness(&hooks_);
  ASSERT_TRUE(harness.StartGuardAndPauseInHandler(/*fail_sigaction=*/true));

  // Unblock `sigaction_fn_` to fail and enter constructor `DrainAndShutdown()`.
  harness.AllowSigactionFailure();

  // Constructor must keep draining and keep FDs open until the handler exits.
  EXPECT_FALSE(harness.WaitForGuardExit(absl::Milliseconds(50)));
  EXPECT_TRUE(IsFdOpen(harness.read_fd()));
  EXPECT_TRUE(IsFdOpen(harness.write_fd()));

  // Concurrent guard construction remains rejected until drain/shutdown
  // finishes.
  EXPECT_TRUE(IsConcurrentGuardRejected());

  harness.UnblockWriteAndJoinHandler();
  ASSERT_TRUE(harness.WaitForGuardExitAndJoin());

  EXPECT_EQ(hooks_.write_calls.load(std::memory_order_acquire), 1);
  EXPECT_EQ(
      hooks_.write_fd_open_during_teardown.load(std::memory_order_acquire), 1);
  EXPECT_EQ(hooks_.write_result_during_teardown.load(std::memory_order_acquire),
            1);
  EXPECT_TRUE(IsFdClosed(harness.read_fd()));
  EXPECT_TRUE(IsFdClosed(harness.write_fd()));
  ASSERT_EQ(raise(SIGINT), 0);
  EXPECT_EQ(g_previous_handler_calls, 1);
  EXPECT_TRUE(ProcessAcceptsNewSigintGuard());
}

TEST_F(ScopedSigintGuardTest, SkipsCallbackWhenStopRequestedBeforeDispatch) {
  absl::Notification watcher_in_read;
  hooks_.watcher_read_entered.store(&watcher_in_read,
                                    std::memory_order_release);

  SigintSyscalls syscalls = DefaultSigintSyscalls();
  syscalls.read = &DeferInterruptByteUntilShutdownRead;

  std::atomic<int> callback_calls{0};
  {
    ScopedSigintGuard sigint_guard = MakeScopedSigintGuardForTesting(
        [&callback_calls]() {
          callback_calls.fetch_add(1, std::memory_order_relaxed);
        },
        syscalls);
    ASSERT_TRUE(
        watcher_in_read.WaitForNotificationWithTimeout(kSignalWaitTimeout));
    ASSERT_EQ(raise(SIGINT), 0);
  }

  EXPECT_TRUE(hooks_.observed_interrupt_before_shutdown.load(
      std::memory_order_acquire));
  EXPECT_EQ(hooks_.deferred_interrupt_reads.load(std::memory_order_acquire), 1);
  EXPECT_EQ(callback_calls.load(std::memory_order_acquire), 0);
}

TEST_F(ScopedSigintGuardTest, PreservesErrnoWhenSignalWriteFails) {
  hooks_.fail_signal_write_eagain.store(true, std::memory_order_release);

  SigintSyscalls syscalls = DefaultSigintSyscalls();
  syscalls.write = &FailWriteWithEagain;
  syscalls.sigaction = &CaptureHandlerSigaction;

  absl::Notification halted;
  ScopedSigintGuard sigint_guard = MakeScopedSigintGuardForTesting(
      [&halted]() { halted.Notify(); }, syscalls);

  void (*const captured_handler)(int) =
      hooks_.captured_sigint_handler.load(std::memory_order_acquire);
  ASSERT_NE(captured_handler, nullptr);

  errno = EDOM;
  captured_handler(SIGINT);
  EXPECT_EQ(errno, EDOM);
  EXPECT_EQ(hooks_.failed_signal_write_calls.load(std::memory_order_acquire),
            1);

  ASSERT_EQ(raise(SIGINT), 0);
  EXPECT_TRUE(halted.WaitForNotificationWithTimeout(kSignalWaitTimeout));
}

}  // namespace
