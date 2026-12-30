"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import type { ItemSummary, LabComparison, LabState, Recommendations, Session, SessionApi, StrategyName, TasteProfile } from "@/lib/api";
import { confidenceWords } from "@/lib/confidence";
import { useBodyFlag } from "@/lib/body-flag";
import { asApiError, switchFailureMessage, withBusyRetry } from "@/lib/retry";
import { forgetSession, touchSession } from "@/lib/session-store";
import { STRATEGIES, strategyMeta } from "@/lib/strategies";

import { LiveRegion } from "../live-region";
import { Plinth } from "../plinth";
import { SessionNav } from "../session/session-nav";
import { StartButton } from "../session/start-button";
import { useSessionApi } from "../session/use-session-api";
import { SiteHeader } from "../site-header";
import { LastSelection } from "./last-selection";
import { LatencyPanel } from "./latency-panel";
import { formatNumber, fromLabComparison, scoredToItems, summariseValue, type Comparison } from "./lab-data";
import { SummaryTable } from "./state-summary";
import { SeriesKey } from "./series-key";
import { StrategySwitcher } from "./strategy-switcher";

const COMPARE_N = 8;

interface LabData {
  lab: LabState;
  session: Session | null;
  profile: TasteProfile | null;
  recs: Recommendations | null;
  comparison: LabComparison | null;
}

function Panel({ title, children, id, className }: { title: string; children: React.ReactNode; id: string; className?: string }) {
  return (
    <section aria-labelledby={id} className={`flex flex-col gap-3 rounded-control bg-lab-panel p-4 sm:p-5 ${className ?? ""}`}>
      <h2 id={id} className="text-lab font-semibold text-lab-ink">
        {title}
      </h2>
      {children}
    </section>
  );
}

export function LabView({ sessionId }: { sessionId: string }) {
  useBodyFlag("lab-page");
  const session = useSessionApi(sessionId);
  useEffect(() => {
    if (session.status === "ready") touchSession(sessionId);
  }, [session.status, sessionId]);

  return (
    <div data-register="lab" data-lab-page className="flex flex-1 flex-col bg-lab-bg text-lab-ink">
      <SiteHeader
        actions={
session.status === "ready" ? <SessionNav sessionId={sessionId} /> : null
        }
      />
      {/* min-h-dvh: keeps the footer below the fold while the Lab data loads (CLS, docs/perf.md). */}
      <main className="mx-auto min-h-dvh w-full max-w-[1280px] flex-1 px-5 pt-4 pb-20 sm:px-8 sm:pt-8 lg:px-16">
        {session.status === "missing" && (
          <div role="alert" className="max-w-md rounded-control bg-lab-panel p-6">
            <h1 className="text-h3 font-semibold text-lab-error">That session isn&apos;t available any more.</h1>
            <p className="mt-2 text-lab-ink-2">Start a new one; it only takes a minute.</p>
            <div className="mt-4">
              <StartButton />
            </div>
          </div>
        )}
        {session.status === "ready" && <LabBody api={session.api} sessionId={sessionId} />}
      </main>
    </div>
  );
}

export function LabBody({
  api,
  sessionId,
  busyWait,
}: {
  api: SessionApi;
  sessionId: string;
  /** How a busy wait sleeps before a retry (tests pass an instant one). */
  busyWait?: (ms: number) => Promise<void>;
}) {
  const [data, setData] = useState<LabData | null>(null);
  const [state, setState] = useState<"loading" | "ready" | "error" | "gone">("loading");
  const [switching, setSwitching] = useState(false);
  const [announcement, setAnnouncement] = useState({ message: "", nonce: 0 });
  const heading = useRef<HTMLHeadingElement>(null);

  const fetchAll = useCallback(
    () =>
      // P5V-02: the drawer often opens right after a burst of requests from the same client; a
      // 429 / 503 on these reads is waited out (Retry-After) instead of leaving the drawer empty.
      withBusyRetry(() => api.getLab(), 2, busyWait).then(async (lab) => {
        // COR-03: the compare reads the active strategy's served (memoised) page, so the page is
        // served first; firing both at once made "overlap with active" depend on which landed first.
        const recsP = withBusyRetry(() => api.getRecommendations(COMPARE_N), 2, busyWait).catch(() => null);
        // Lab calls share a small rate bucket and worker pool (SEC-P2-01): wait out a 429 / 503.
        const comparisonP = recsP.then(() => withBusyRetry(() => api.compareStrategies(COMPARE_N), 2, busyWait)).catch(() => null);
        const [session, profile, recs, comparison] = await Promise.all([
          api.getSession().catch(() => null),
          api.getProfile().catch(() => null),
          recsP,
          comparisonP,
        ]);
        return { lab, session, profile, recs, comparison } satisfies LabData;
      }),
    [api, busyWait],
  );

  const apply = useCallback((p: Promise<LabData>) => {
    return p
      .then((d) => {
        setData(d);
        setState("ready");
      })
      .catch((error: unknown) => setState(asApiError(error).sessionGone ? "gone" : "error"));
  }, []);

  const load = useCallback(() => apply(fetchAll()), [apply, fetchAll]);

  useEffect(() => {
    let cancelled = false;
    fetchAll()
      .then((d) => {
        if (cancelled) return;
        setData(d);
        setState("ready");
      })
      .catch((error: unknown) => !cancelled && setState(asApiError(error).sessionGone ? "gone" : "error"));
    return () => {
      cancelled = true;
    };
  }, [fetchAll]);

  const ready = state === "ready";
  useEffect(() => {
    if (ready) heading.current?.focus({ preventScroll: true });
  }, [ready]);

  const onSwitch = async (strategy: StrategyName) => {
    setSwitching(true);
    try {
      const res = await api.setStrategy(strategy);
      const name = strategyMeta(strategy).name;
      setAnnouncement((a) => ({
        message: `Switched to ${name}. Replayed ${res.replayed_events} logged events (reactions, edits and served pages) into it.`,
        nonce: a.nonce + 1,
      }));
      toast(`Switched to ${name}. Replayed ${res.replayed_events} logged ${res.replayed_events === 1 ? "event" : "events"} (reactions, edits and served pages).`, { id: "lab-switch" });
      await load();
    } catch (error) {
      toast(switchFailureMessage(error), { id: "lab-switch" });
    } finally {
      setSwitching(false);
    }
  };

  if (state === "gone") {
    return (
      <div role="alert" className="max-w-md rounded-control bg-lab-panel p-6">
        <h1 className="text-h3 font-semibold text-lab-error">That session isn&apos;t available any more.</h1>
        <div className="mt-4">
          <GoneAction sessionId={sessionId} />
        </div>
      </div>
    );
  }
  if (state === "error") {
    return (
      <div role="alert" className="max-w-md rounded-control bg-lab-panel p-6">
        <h1 className="text-h3 font-semibold text-lab-error">Couldn&apos;t load the Lab state.</h1>
        <p className="mt-2 text-lab-ink-2">The server didn&apos;t respond. The session is unchanged.</p>
        <button type="button" onClick={() => void load()} className="mt-4 min-h-9 rounded-control px-3 text-lab-ink ring-1 ring-lab-edge">
          Try again
        </button>
      </div>
    );
  }
  if (!data) {
    return (
      <div aria-busy="true" className="grid gap-4 lg:grid-cols-2">
        <div className="h-40 rounded-control bg-lab-panel" />
        <div className="h-40 rounded-control bg-lab-panel" />
      </div>
    );
  }

  const { lab, session, profile, recs, comparison } = data;
  const active = strategyMeta(lab.strategy);
  const available = lab.available_strategies.map((s) => s.name);
  const serverDescriptions = new Map(lab.available_strategies.map((s) => [s.name, s.description]));
  const comparisons: Comparison[] = comparison
    ? fromLabComparison(comparison)
    : recs
      ? [
          {
            strategy: lab.strategy,
            items: scoredToItems(recs.items),
            recommendMs: recs.latency_ms,
            replayMs: null,
            replayedEvents: null,
            overlap: null,
            cached: false,
          },
        ]
      : [];
  const noEvents = (session?.stats.interactions_total ?? 0) === 0 && !lab.last_selection;

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center gap-3">
          <h1 ref={heading} tabIndex={-1} className="text-h1 font-medium text-lab-ink focus:outline-none">
            Lab
          </h1>
          <span className="rounded-full bg-lab-accent px-2.5 py-0.5 text-caption font-medium text-lab-bg">Lab on</span>
        </div>
        <p className="max-w-[66ch] text-lab text-lab-ink-2">
          The workshop behind the gallery: the active model, why it chose what it showed, and how fast it answered. Embedding{" "}
          <span className="text-lab-ink">{lab.embedding.model}</span> ({lab.embedding.dim}-d), state version{" "}
          <span className="tabular-nums text-lab-ink">{lab.state_version}</span>, {formatNumber(lab.state_size_bytes)} bytes.
        </p>
      </div>

      <Panel title="Strategy" id="lab-strategy">
        <StrategySwitcher active={lab.strategy} available={available} busy={switching} onSwitch={(s) => void onSwitch(s)} />
        <p className="max-w-[72ch] text-lab text-lab-ink-2" data-testid="active-explainer">
          <span className="font-medium text-lab-ink">{active.name}.</span> {active.explainer || serverDescriptions.get(lab.strategy)}
        </p>
      </Panel>

      {noEvents && (
        <p className="rounded-control bg-lab-panel p-4 text-lab text-lab-ink-2">
          No events yet. React to a piece and the model state appears here.
        </p>
      )}

      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-2" data-testid="lab-panels">
        <Panel title="Why these items" id="lab-why">
          <LastSelection selection={lab.last_selection} />
        </Panel>

        <Panel title="Model state" id="lab-state">
          <SummaryTable data={lab.state_summary} />
          {session && (
            <div className="border-t border-lab-edge/40 pt-3">
              <h3 className="text-lab font-medium text-lab-ink">Evidence</h3>
              <dl className="mt-2 grid grid-cols-[repeat(5,minmax(0,1fr))] gap-2 text-lab tabular-nums" data-testid="lab-evidence">
                {(["swipe", "pair", "grid", "feed"] as const).map((m) => (
                  <div key={m}>
                    <dt className="text-lab-ink-2">{m}</dt>
                    <dd className="text-lab-ink">{session.stats.by_mode[m]}</dd>
                  </div>
                ))}
                <div>
                  <dt className="text-lab-ink-2">edits</dt>
                  <dd className="text-lab-ink">{session.stats.edits_total}</dd>
                </div>
              </dl>
            </div>
          )}
        </Panel>

        <Panel title="Facets" id="lab-facets">
          {profile && profile.facets.length > 0 ? (
            <table className="w-full table-fixed text-left text-lab tabular-nums">
              <caption className="sr-only">Facets of the active strategy</caption>
              <colgroup>
                <col />
                <col className="w-10" />
                <col className="w-16" />
                <col className="w-24" />
                <col className="w-14" />
              </colgroup>
              <thead className="text-lab-ink-2">
                <tr>
                  <th scope="col" className="py-1 font-medium">Facet</th>
                  <th scope="col" className="py-1 text-right font-medium">n</th>
                  <th scope="col" className="py-1 text-right font-medium">weight</th>
                  <th scope="col" className="py-1 text-right font-medium">confidence</th>
                  <th scope="col" className="py-1 text-right font-medium">boost</th>
                </tr>
              </thead>
              <tbody>
                {profile.facets.map((f) => (
                  <tr key={f.id} className="border-t border-lab-edge/40">
                    <td className="py-1.5 break-words">
                      <span className="text-lab-ink-2">{f.id}</span> <span className="hedge text-lab-ink">{f.label ?? "unnamed"}</span>
                      {f.muted && <span className="ml-1 text-lab-ink-2">(muted)</span>}
                    </td>
                    <td className="py-1.5 text-right">{f.supporting_interactions}</td>
                    <td className="py-1.5 text-right">{formatNumber(f.weight)}</td>
                    <td className="py-1.5 text-right" title={confidenceWords(f.confidence, f.supporting_interactions)}>
                      {formatNumber(f.confidence)}
                    </td>
                    <td className="py-1.5 text-right">×{formatNumber(f.boost)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="text-lab text-lab-ink-2">This strategy reports no facets yet.</p>
          )}
        </Panel>

        <Panel title="Latency" id="lab-latency">
          {/* The sparkline table keeps its width; on a phone it scrolls inside the panel, not the page. */}
          <div
            // Focusable so keyboard users can scroll the table on a phone (axe scrollable-region-focusable).
            tabIndex={0}
            role="region"
            aria-label="Latency per call"
            className="-mx-1 overflow-x-auto rounded-sm px-1 focus-visible:outline-2 focus-visible:outline-offset-2"
          >
            <LatencyPanel lab={lab} />
          </div>
        </Panel>
      </div>

      <Panel title="Same events, different strategies" id="lab-compare">
        <p className="max-w-[72ch] text-lab text-lab-ink-2">
          Top recommendations from each strategy, all fed the same event log
          {comparison ? ` (${comparison.event_count} events)` : ""}. Overlap is the share of a list the active strategy
          also ranks.
          {!comparison && " The comparison didn't load, so only the active strategy is shown."}
        </p>
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 sm:grid-cols-2 lg:grid-cols-3" data-testid="lab-comparisons">
          {comparisons.map((c) => (
            <ComparisonColumn key={c.strategy} comparison={c} active={c.strategy === lab.strategy} />
          ))}
        </div>
      </Panel>

      <Panel title="How each strategy works" id="lab-explainers">
        <dl className="grid grid-cols-[minmax(0,1fr)] gap-4 text-lab sm:grid-cols-2">
          {STRATEGIES.map((s) => (
            <div key={s.id} className="flex flex-col gap-1">
              <dt className="flex items-center gap-2 font-medium text-lab-ink">
                <SeriesKey id={s.id} />
                {s.name}
                {s.id === lab.strategy && <span className="text-caption text-lab-accent">active</span>}
              </dt>
              <dd className="text-lab-ink-2">{s.explainer}</dd>
            </div>
          ))}
        </dl>
      </Panel>

      <details className="rounded-control bg-lab-panel p-4 sm:p-5">
        <summary className="cursor-pointer text-lab font-semibold text-lab-ink">Raw state summary</summary>
        <pre className="mt-3 max-h-96 overflow-auto font-mono text-lab-mono text-lab-ink-2" data-testid="raw-state">
          {JSON.stringify(summariseValue(lab.state_summary), null, 2)}
        </pre>
      </details>
      <LiveRegion message={announcement.message} nonce={announcement.nonce} />
    </div>
  );
}

function ComparisonColumn({ comparison, active }: { comparison: Comparison; active: boolean }) {
  const meta = strategyMeta(comparison.strategy);
  return (
    <div className="flex flex-col gap-2 rounded-control bg-lab-bg/60 p-3" data-testid="comparison" data-strategy={comparison.strategy}>
      <p className="flex items-center gap-2 text-lab font-medium text-lab-ink">
        <SeriesKey id={comparison.strategy} />
        {meta.name}
        {active && <span className="text-caption text-lab-accent">active</span>}
      </p>
      <p className="flex flex-wrap gap-x-3 text-lab-mono text-lab-ink-2 tabular-nums" data-testid="comparison-stats">
        {comparison.overlap !== null && <span>overlap {Math.round(comparison.overlap * 100)}%</span>}
        {comparison.recommendMs !== null && <span>recommend {formatNumber(comparison.recommendMs)} ms</span>}
        {comparison.replayMs !== null && comparison.replayedEvents !== null && comparison.replayedEvents > 0 && (
          <span>
            replay {comparison.replayedEvents} in {formatNumber(comparison.replayMs)} ms
          </span>
        )}
        {comparison.cached && <span>cached</span>}
      </p>
      <ul className="grid grid-cols-4 gap-1.5">
        {comparison.items.slice(0, COMPARE_N).map((item: ItemSummary) => (
          <li key={item.id}>
            <Plinth item={item} sizes="72px" maxObjectPx={72} />
          </li>
        ))}
      </ul>
    </div>
  );
}

function GoneAction({ sessionId }: { sessionId: string }) {
  useEffect(() => forgetSession(sessionId), [sessionId]);
  return <StartButton />;
}
