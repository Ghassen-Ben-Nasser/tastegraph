/**
 * In-page signal that a session's server state changed (an event, a profile edit or a strategy
 * switch was accepted). Live views that are not the ones making the change, such as the Lab
 * drawer, subscribe and refetch. Nothing leaves the page; listeners are per session id.
 */
type Listener = () => void;

const listeners = new Map<string, Set<Listener>>();

export function subscribeSessionChanged(sessionId: string, listener: Listener): () => void {
  let set = listeners.get(sessionId);
  if (!set) {
    set = new Set();
    listeners.set(sessionId, set);
  }
  set.add(listener);
  return () => {
    set.delete(listener);
    if (set.size === 0) listeners.delete(sessionId);
  };
}

export function notifySessionChanged(sessionId: string): void {
  for (const listener of [...(listeners.get(sessionId) ?? [])]) listener();
}
