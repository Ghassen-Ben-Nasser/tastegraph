"use client";

/**
 * Polite live region. Every outcome that motion shows is also announced here in words
 * (DESIGN.md 8.4). The `nonce` lets the same sentence be announced twice in a row.
 */
export function LiveRegion({ message, nonce = 0 }: { message: string; nonce?: number }) {
  return (
    <div role="status" aria-live="polite" aria-atomic="true" className="sr-only" data-nonce={nonce}>
      {message}
    </div>
  );
}
