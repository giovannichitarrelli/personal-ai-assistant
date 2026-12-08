/**
 * Background work that runs after the reply has been delivered.
 *
 * The whole point is NOT being awaitable: memory extraction costs a model call
 * (~1s) and changes nothing the user is about to read. Holding it inside the
 * turn would delay the reply in exchange for nothing.
 *
 * In serverless, plain fire-and-forget is a trap: the platform freezes the
 * instance as soon as the response closes and the promise dies midway. There,
 * this is where `waitUntil(protectedPromise)` goes — it registers the work with
 * the invocation, which only ends when the work does, without holding the
 * response stream. A long-lived Node process (this CLI, the tests) is never
 * frozen, so tracking the promise for `drainBackground` is enough.
 *
 * Returns `void` on purpose: handing back the promise would invite someone to
 * `await` it and undo the whole effect.
 */
const pending = new Set<Promise<void>>();

export function scheduleInBackground(task: () => Promise<unknown>, label: string): void {
  let promise: Promise<unknown>;
  try {
    promise = task();
  } catch (error) {
    // Synchronous error while building the task: log and move on.
    console.error(`[agent] ${label} failed before starting:`, error);
    return;
  }

  // A rejection here is background work failing. It must not become an
  // unhandledRejection that takes the process down after the reply is ready.
  const guarded: Promise<void> = promise.then(
    () => undefined,
    (error) => {
      console.error(`[agent] ${label} failed in the background:`, error);
    },
  );
  pending.add(guarded);
  void guarded.finally(() => pending.delete(guarded));
}

/**
 * Waits for every scheduled task, including tasks scheduled while draining.
 * Call before exiting the process (the CLI's /quit) so nothing is cut short.
 */
export async function drainBackground(): Promise<void> {
  while (pending.size > 0) {
    await Promise.all([...pending]);
  }
}
