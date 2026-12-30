#include <iostream>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <vector>

// Standard CUDART API — resolved via LD_PRELOAD when libvgre_cudart.so is loaded
extern "C" {
typedef int cudaError_t;
typedef struct CUstream_st *cudaStream_t;
typedef struct CUevent_st *cudaEvent_t;

cudaError_t cudaStreamCreate(cudaStream_t *pStream);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags);

cudaError_t cudaEventCreate(cudaEvent_t *event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaLaunchHostFunc(cudaStream_t stream, void (*fn)(void *), void *userData);
cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t count, int kind, cudaStream_t stream);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaDeviceSynchronize(void);
}

static int g_failed = 0;
static void expect(bool ok, const char *what) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
  if (!ok) ++g_failed;
}

// A stream task that holds its stream until told to go on, then stores a value.
struct Gate {
  std::atomic<bool> entered{false}, open{false};
  int value = 0;
  static void run(void *p) {
    auto *g = static_cast<Gate *>(p);
    g->entered = true;
    while (!g->open) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    g->value = 42;
  }
};
static void copyValue(void *p) {   // {from, to}
  auto **v = static_cast<int **>(p);
  *v[1] = *v[0];
}

// Every wait lasts as long as the work: 5 seconds used to be the limit, after which streams went on
// out of order and the calls reported success.
static void longWork() {
  cudaStream_t a, b;
  cudaStreamCreate(&a);
  cudaStreamCreate(&b);
  cudaEvent_t done;
  cudaEventCreate(&done);
  Gate gate;
  int seenByB = 0, copied = 0, seenAfterEvent = 0, seenAfterDevice = 0;
  int *fromTo[2] = {&gate.value, &seenByB};
  cudaLaunchHostFunc(a, Gate::run, &gate);
  cudaEventRecord(done, a);
  cudaStreamWaitEvent(b, done, 0);
  cudaLaunchHostFunc(b, copyValue, fromTo);
  std::thread copier([&] { cudaMemcpyAsync(&copied, &gate.value, sizeof(int), 0, a); });
  std::thread eventWaiter([&] { cudaEventSynchronize(done); seenAfterEvent = gate.value; });
  std::thread deviceWaiter([&] { cudaDeviceSynchronize(); seenAfterDevice = gate.value; });
  std::thread opener([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(5600));
    gate.open = true;
  });
  const cudaError_t e = cudaStreamSynchronize(b);
  expect(e == 0 && seenByB == 42, "a stream waits for an event for more than 5 s, and so does cudaStreamSynchronize");
  copier.join();
  eventWaiter.join();
  deviceWaiter.join();
  opener.join();
  cudaStreamSynchronize(a);
  expect(copied == 42, "an asynchronous copy keeps its place behind long work");
  expect(seenAfterEvent == 42, "cudaEventSynchronize waits for long work");
  expect(seenAfterDevice == 42, "cudaDeviceSynchronize waits for long work");
  cudaEventDestroy(done);
  cudaStreamDestroy(a);
  cudaStreamDestroy(b);
}

// The wait is for the recording at the time of the call, and needs the event no longer after it.
static void eventReused() {
  cudaStream_t a, b, c;
  cudaStreamCreate(&a);
  cudaStreamCreate(&b);
  cudaStreamCreate(&c);
  cudaEvent_t ev;
  cudaEventCreate(&ev);
  Gate first, second;
  int seen = 0;
  int *fromTo[2] = {&first.value, &seen};
  cudaLaunchHostFunc(a, Gate::run, &first);
  cudaEventRecord(ev, a);
  cudaStreamWaitEvent(b, ev, 0);
  cudaLaunchHostFunc(b, copyValue, fromTo);
  cudaLaunchHostFunc(c, Gate::run, &second);
  cudaEventRecord(ev, c);
  cudaEventDestroy(ev);
  first.open = true;
  expect(cudaStreamSynchronize(b) == 0 && seen == 42 && !second.open,
         "a wait keeps the recording it was given when the event is recorded again and destroyed");
  second.open = true;
  cudaStreamSynchronize(c);
  for (cudaStream_t s : {a, b, c}) cudaStreamDestroy(s);
}

// More waiting streams than worker threads: the task they wait for still gets a thread.
static void manyWaiters() {
  const unsigned n = 2 * std::thread::hardware_concurrency() + 4;
  cudaStream_t producer, opener;
  cudaStreamCreate(&producer);
  cudaStreamCreate(&opener);
  cudaEvent_t ev;
  cudaEventCreate(&ev);
  Gate gate;
  cudaLaunchHostFunc(producer, Gate::run, &gate);
  cudaEventRecord(ev, producer);
  std::vector<cudaStream_t> waiters(n);
  std::vector<int> seen(n, 0);
  std::vector<int *> args(2 * n);
  for (unsigned i = 0; i < n; ++i) {
    cudaStreamCreate(&waiters[i]);
    args[2 * i] = &gate.value;
    args[2 * i + 1] = &seen[i];
    cudaStreamWaitEvent(waiters[i], ev, 0);
    cudaLaunchHostFunc(waiters[i], copyValue, &args[2 * i]);
  }
  while (!gate.entered) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));   // the waiters take every worker
  cudaLaunchHostFunc(opener, [](void *g) { static_cast<Gate *>(g)->open = true; }, &gate);
  bool all = true;
  for (unsigned i = 0; i < n; ++i) all = cudaStreamSynchronize(waiters[i]) == 0 && seen[i] == 42 && all;
  expect(all, "more streams wait for an event than there are worker threads");
  cudaEventDestroy(ev);
  for (cudaStream_t s : waiters) cudaStreamDestroy(s);
  cudaStreamDestroy(producer);
  cudaStreamDestroy(opener);
}

// A callback cannot wait for the stream it runs on; a copy it asks for still happens.
static void fromACallback() {
  struct Args { cudaStream_t s; cudaError_t stream = 0, device = 0, copy = -1; int from = 7, to = 0; } a;
  cudaStreamCreate(&a.s);
  cudaLaunchHostFunc(a.s, [](void *p) {
    auto *x = static_cast<Args *>(p);
    x->stream = cudaStreamSynchronize(x->s);
    x->device = cudaDeviceSynchronize();
    x->copy = cudaMemcpyAsync(&x->to, &x->from, sizeof(int), 0, x->s);
  }, &a);
  expect(cudaStreamSynchronize(a.s) == 0 && a.stream == 800 && a.device == 800,
         "waiting for its own stream in a callback is cudaErrorNotPermitted");
  expect(a.copy == 0 && a.to == 7, "a copy requested in a callback is made");
  cudaStreamDestroy(a.s);
}

// On another device, callbacks and events use that device's queue like everything else.
static void secondDevice() {
  if (cudaSetDevice(1) != 0) { expect(false, "a second device"); return; }
  cudaStream_t s;
  cudaStreamCreate(&s);
  Gate gate;
  cudaLaunchHostFunc(s, Gate::run, &gate);
  std::thread opener([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    gate.open = true;
  });
  const cudaError_t e = cudaStreamSynchronize(s);
  expect(e == 0 && gate.value == 42, "cudaStreamSynchronize on device 1 waits for its host function");
  opener.join();
  cudaStreamDestroy(s);
  cudaSetDevice(0);
}

static std::atomic<int> g_workOrder{0};

int main() {
#ifdef _WIN32
  _putenv_s("VGRE_DEVICE_COUNT", "2");
#else
  setenv("VGRE_DEVICE_COUNT", "2", 1);
#endif
  std::cout << "--- Testing cudaStreamWaitEvent ---\n";

  cudaStream_t streamA, streamB;
  if (cudaStreamCreate(&streamA) != 0 || cudaStreamCreate(&streamB) != 0) {
    std::cerr << "Stream creation failed.\n";
    return 1;
  }

  cudaEvent_t event;
  if (cudaEventCreate(&event) != 0) {
    std::cerr << "Event creation failed.\n";
    return 1;
  }

  // Simulate async work on streamA followed by an event record.
  // In a real GPU this would be a kernel; on CPU VGRE we use the
  // stream task queue.  We verify ordering by having streamB wait
  // on the event and then checking a completion order flag.

  std::cout << "Recording event on streamA...\n";
  if (cudaEventRecord(event, streamA) != 0) {
    std::cerr << "Event record failed.\n";
    return 1;
  }

  // Make streamB wait for the event before any subsequent work.
  std::cout << "Making streamB wait on event (flags=0)...\n";
  if (cudaStreamWaitEvent(streamB, event, 0) != 0) {
    std::cerr << "cudaStreamWaitEvent failed.\n";
    return 1;
  }

  // Verify the event was actually recorded by synchronizing on it.
  std::cout << "Synchronizing on event...\n";
  if (cudaEventSynchronize(event) != 0) {
    std::cerr << "Event synchronize failed.\n";
    return 1;
  }

  // Synchronize both streams to drain all work.
  if (cudaStreamSynchronize(streamA) != 0 || cudaStreamSynchronize(streamB) != 0) {
    std::cerr << "Stream synchronize failed.\n";
    return 1;
  }

  // Test with a null event (should return error).
  std::cout << "Testing null event rejection...\n";
  cudaError_t nullErr = cudaStreamWaitEvent(streamA, nullptr, 0);
  if (nullErr == 0) {
    std::cerr << "ERROR: cudaStreamWaitEvent accepted a null event.\n";
    return 1;
  }
  std::cout << "Null event correctly rejected (error=" << nullErr << ").\n";

  // Cleanup
  cudaEventDestroy(event);
  cudaStreamDestroy(streamA);
  cudaStreamDestroy(streamB);

  eventReused();
  manyWaiters();
  fromACallback();
  secondDevice();
  longWork();
  return g_failed ? 1 : 0;
}
