/*
 * Give threads created with default attributes an 8 MiB stack on macOS, the
 * size glibc gives them on Linux (RLIMIT_STACK), instead of the 512 KiB macOS
 * gives them whatever ``ulimit -s`` says.
 *
 * Why: PoCL's CPU driver starts its worker threads with
 * ``pthread_create(&t, NULL, ...)`` and runs every work-group function on
 * them.  A work-group function keeps one copy of each private variable per
 * work-item on its stack, so a kernel with large private arrays and a large
 * work-group needs more than 512 KiB.  On macOS the worker then runs into its
 * stack guard page and the process dies with SIGBUS ("Fatal Python error: Bus
 * error", reported from a thread with no Python frames of its own).  PoCL can
 * cap the work-group size by the thread stack size, but only when it is built
 * with HOST_CPU_ENABLE_STACK_SIZE_CHECK, which conda-forge's build does not
 * set, and it cannot set the stack size of its threads anywhere but Linux.
 *
 * Use: build with
 *     clang -dynamiclib -O2 -o libmacos_thread_stack.dylib macos_thread_stack.c
 * and start Python, and only Python, with DYLD_INSERT_LIBRARIES pointing at
 * the result.  Set MACOS_THREAD_STACK_REPORT=1 to have it name, on stderr,
 * each library that created such a thread (once per library).
 *
 * Once loaded, it removes DYLD_INSERT_LIBRARIES from its process's
 * environment, so the processes that process starts do not inherit it.
 * Where dyld honours the variable in Apple's own tools (a GitHub runner does),
 * it would try to insert this arm64 library into those arm64e processes, and
 * dyld stops a process whose inserted library it cannot load.
 *
 * Only calls with a NULL attribute pointer change; a caller that passes
 * attributes keeps them.  Threads Python starts pass attributes (CPython asks
 * for 16 MiB on macOS), so only native libraries are affected.
 */

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define STACK_SIZE ((size_t)8 << 20)
#define MAX_REPORTED 32

static pthread_mutex_t report_lock = PTHREAD_MUTEX_INITIALIZER;
static const char *reported[MAX_REPORTED];
static int nreported;

static void report(const void *caller)
{
  static int enabled = -1;
  if (enabled < 0) {
    const char *flag = getenv("MACOS_THREAD_STACK_REPORT");
    enabled = flag != NULL && flag[0] != '\0' && flag[0] != '0';
  }
  if (!enabled)
    return;

  Dl_info info;
  const char *image = dladdr(caller, &info) && info.dli_fname
                          ? info.dli_fname : "(unknown image)";
  pthread_mutex_lock(&report_lock);
  int seen = 0;
  for (int i = 0; i < nreported; ++i)
    seen |= reported[i] == image;
  if (!seen && nreported < MAX_REPORTED) {
    reported[nreported++] = image;
    fprintf(stderr, "macos_thread_stack: %zu MiB stack for threads from %s\n",
            STACK_SIZE >> 20, image);
  }
  pthread_mutex_unlock(&report_lock);
}

static int stack_sized_pthread_create(pthread_t *thread,
                                      const pthread_attr_t *attr,
                                      void *(*start)(void *), void *arg)
{
  if (attr != NULL)
    return pthread_create(thread, attr, start, arg);

  pthread_attr_t sized;
  if (pthread_attr_init(&sized) != 0)
    return pthread_create(thread, NULL, start, arg);
  int sized_ok = pthread_attr_setstacksize(&sized, STACK_SIZE) == 0;
  int err = pthread_create(thread, sized_ok ? &sized : NULL, start, arg);
  pthread_attr_destroy(&sized);
  if (err == 0 && sized_ok)
    report(__builtin_return_address(0));
  return err;
}

/* Runs before the program's own initializers and main(), so Python's
 * os.environ, and with it every subprocess, never sees the variable. */
__attribute__((constructor)) static void forget_insertion(void)
{
  unsetenv("DYLD_INSERT_LIBRARIES");
}

/* dyld's interposing: every image but this one that calls pthread_create
 * calls stack_sized_pthread_create instead, and the call above, from this
 * image, still reaches the real one. */
__attribute__((used)) static const struct {
  const void *replacement;
  const void *replacee;
} interpose_pthread_create __attribute__((section("__DATA,__interpose"))) = {
    (const void *)&stack_sized_pthread_create,
    (const void *)&pthread_create,
};
