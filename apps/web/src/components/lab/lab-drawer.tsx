"use client";

import { X } from "lucide-react";
import Link from "next/link";
import { Dialog as DialogPrimitive } from "radix-ui";
import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { toast } from "sonner";

import type { LabState, SessionApi, StrategyName } from "@/lib/api";
import { switchFailureMessage } from "@/lib/retry";
import { subscribeSessionChanged } from "@/lib/session-events";
import { strategyMeta } from "@/lib/strategies";

import { LiveRegion } from "../live-region";
import { useSessionApi } from "../session/use-session-api";
import { formatNumber } from "./lab-data";
import { LastSelection } from "./last-selection";
import { LatencyPanel } from "./latency-panel";
import { StrategySwitcher } from "./strategy-switcher";

/*
 * Lab drawer (DESIGN.md 9.8, brief 1.1.7): the workshop view over the live stage. Opened by the
 * header "Lab" button or the ` key; it is non-modal, so the stage stays usable beside it, and it
 * refetches the Lab state after every accepted event, edit or strategy switch. The open state
 * survives the stage-to-stage route changes for the tab (sessionStorage).
 */

const STORAGE_KEY = "tastegraph:lab-drawer";
const listeners = new Set<() => void>();
let memoryOpen = false;

function readOpen(): boolean {
  try {
    return window.sessionStorage.getItem(STORAGE_KEY) === "1";
  } catch {
    return memoryOpen;
  }
}

export function setLabDrawerOpen(open: boolean): void {
  memoryOpen = open;
  try {
    if (open) window.sessionStorage.setItem(STORAGE_KEY, "1");
    else window.sessionStorage.removeItem(STORAGE_KEY);
  } catch {
    // Storage blocked: the in-memory flag still works for this page.
  }
  for (const l of [...listeners]) l();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useLabDrawerOpen(): boolean {
  return useSyncExternalStore(subscribe, readOpen, () => false);
}

/** True when a key press should not be taken as a shortcut (the person is typing). */
export function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
}

export function LabDrawer({
  sessionId,
  open,
  autoFocus = true,
}: {
  sessionId: string;
  open: boolean;
  /** False when opened by the ` key: focus stays on the stage so its keys keep working. */
  autoFocus?: boolean;
}) {
  const session = useSessionApi(sessionId);
  return (
    <DialogPrimitive.Root open={open} onOpenChange={setLabDrawerOpen} modal={false}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Content
          data-register="lab"
          data-testid="lab-drawer"
          aria-describedby={undefined}
          // Non-modal side panel: clicking or focusing the stage must not close it.
          onInteractOutside={(e) => e.preventDefault()}
          onOpenAutoFocus={(e) => {
            if (!autoFocus) e.preventDefault();
          }}
          onCloseAutoFocus={(e) => e.preventDefault()}
          className="fixed inset-x-0 bottom-0 z-40 flex max-h-[70dvh] flex-col overflow-hidden rounded-t-control bg-lab-bg text-lab-ink shadow-float sm:inset-x-auto sm:top-0 sm:right-0 sm:bottom-0 sm:max-h-none sm:w-[440px] sm:rounded-none"
        >
          <div className="flex items-center gap-3 border-b border-lab-edge/40 px-4 py-3">
            <DialogPrimitive.Title className="text-h3 font-semibold text-lab-ink">Lab</DialogPrimitive.Title>
            <span className="rounded-full bg-lab-accent px-2.5 py-0.5 text-caption font-medium text-lab-bg">Live</span>
            <Link
              href={`/s/${sessionId}/lab`}
              className="ml-auto rounded-control text-label font-medium text-lab-accent underline-offset-4 hover:underline"
            >
              Full Lab
            </Link>
            <DialogPrimitive.Close
              aria-label="Close Lab"
              className="inline-flex size-9 items-center justify-center rounded-control text-lab-ink-2 hover:text-lab-ink"
            >
              <X aria-hidden="true" className="size-4" strokeWidth={1.5} />
            </DialogPrimitive.Close>
          </div>
          <div className="flex-1 overflow-y-auto px-4 py-4">
            {session.status === "ready" ? (
              <LabDrawerBody api={session.api} />
            ) : (
              <p className="text-lab text-lab-ink-2">{session.status === "missing" ? "That session isn't available any more." : "Loading."}</p>
            )}
          </div>
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  );
}

export function LabDrawerBody({ api }: { api: SessionApi }) {
  const [lab, setLab] = useState<LabState | null>(null);
  const [failed, setFailed] = useState(false);
  const [switching, setSwitching] = useState(false);
  const [announcement, setAnnouncement] = useState({ message: "", nonce: 0 });

  const refresh = useCallback(() => {
    api
      .getLab()
      .then((next) => {
        setLab(next);
        setFailed(false);
      })
      .catch(() => setFailed(true));
  }, [api]);

  useEffect(() => {
    refresh();
    return subscribeSessionChanged(api.sessionId, refresh);
  }, [api.sessionId, refresh]);

  const onSwitch = async (strategy: StrategyName) => {
    setSwitching(true);
    try {
      const res = await api.setStrategy(strategy);
      const name = strategyMeta(strategy).name;
      setAnnouncement((a) => ({ message: `Switched to ${name}. Replayed ${res.replayed_events} logged events (reactions, edits and served pages) into it.`, nonce: a.nonce + 1 }));
      toast(`Switched to ${name}. Replayed ${res.replayed_events} logged ${res.replayed_events === 1 ? "event" : "events"} (reactions, edits and served pages).`, { id: "lab-switch" });
    } catch (error) {
      toast(switchFailureMessage(error), { id: "lab-switch" });
    } finally {
      setSwitching(false);
    }
  };

  if (!lab) {
    return failed ? (
      <p role="alert" className="text-lab text-lab-error">
        Couldn&apos;t load the Lab state. It retries after your next reaction.
      </p>
    ) : (
      <div aria-busy="true" className="h-40 rounded-control bg-lab-panel" />
    );
  }

  return (
    <div className="flex flex-col gap-5" data-testid="lab-drawer-body" data-state-version={lab.state_version}>
      <section aria-labelledby="lab-drawer-strategy" className="flex flex-col gap-2">
        <h3 id="lab-drawer-strategy" className="text-lab font-semibold text-lab-ink">
          Strategy
        </h3>
        <StrategySwitcher
          active={lab.strategy}
          available={lab.available_strategies.map((s) => s.name)}
          busy={switching}
          onSwitch={(s) => void onSwitch(s)}
        />
        <p className="text-lab text-lab-ink-2">
          State version <span className="tabular-nums text-lab-ink">{lab.state_version}</span>,{" "}
          {formatNumber(lab.state_size_bytes)} bytes, {lab.embedding.model}.
        </p>
      </section>
      <section aria-labelledby="lab-drawer-why" className="flex flex-col gap-2">
        <h3 id="lab-drawer-why" className="text-lab font-semibold text-lab-ink">
          Why these items
        </h3>
        <LastSelection selection={lab.last_selection} />
      </section>
      <section aria-labelledby="lab-drawer-latency" className="flex flex-col gap-2">
        <h3 id="lab-drawer-latency" className="text-lab font-semibold text-lab-ink">
          Latency
        </h3>
        <div
            // Focusable so keyboard users can scroll the table on a phone (axe scrollable-region-focusable).
            tabIndex={0}
            role="region"
            aria-label="Latency per call"
            className="-mx-1 overflow-x-auto rounded-sm px-1 focus-visible:outline-2 focus-visible:outline-offset-2"
          >
          <LatencyPanel lab={lab} />
        </div>
      </section>
      <LiveRegion message={announcement.message} nonce={announcement.nonce} />
    </div>
  );
}
