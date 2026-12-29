"use client";

import { Bookmark, Check, Heart, X } from "lucide-react";
import { useRef, useState, type KeyboardEvent, type Ref } from "react";
import { toast } from "sonner";

import { ApiError, newIdempotencyKey, type FeedVerdict, type ScoredItem, type SessionApi } from "@/lib/api";
import { categoryLabel } from "@/lib/media";
import { cn } from "@/lib/utils";

import { Plinth } from "../plinth";
import { Tooltip, TooltipContent, TooltipTrigger } from "../ui/tooltip";
import { WhyPopover } from "./why-popover";

const ACTIONS: { verdict: FeedVerdict; label: string; done: string; key: string; Icon: typeof Heart }[] = [
  { verdict: "like", label: "Like", done: "Liked", key: "y", Icon: Heart },
  { verdict: "dislike", label: "Not for me", done: "Not for me", key: "x", Icon: X },
  { verdict: "save", label: "Save", done: "Saved", key: "s", Icon: Bookmark },
];

export const REC_SIZES = "(max-width: 640px) 45vw, (max-width: 1024px) 30vw, 280px";

/** Wildcard tag for exploration slots: brass on brass-wash, inside the plinth inset. */
export function WildcardTag() {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          tabIndex={0}
          className="absolute bottom-2 left-2 rounded-full border border-brass bg-brass-wash px-2 py-0.5 text-caption font-medium text-brass"
        >
          Wildcard
        </span>
      </TooltipTrigger>
      <TooltipContent className="bg-scrim text-plinth">
        We added this one to explore beyond what you&apos;ve picked so far.
      </TooltipContent>
    </Tooltip>
  );
}

export interface RecommendationCardProps {
  rec: ScoredItem;
  api: SessionApi;
  /** Roving tabindex: only the active tile is in the tab order. */
  tabIndex?: number;
  onFocus?: () => void;
  /** Called after the server accepted a reaction (drives the "Refresh list" nudge). */
  onFeedback?: (verdict: FeedVerdict) => void;
  ref?: Ref<HTMLElement>;
}

/**
 * One recommendation: plinth, wall label, then feedback that posts `feed` events. Feedback is
 * optimistic and rolls back with a toast if it does not save. The list never reshuffles under
 * the cursor; new ranking applies on "Refresh list" or "Show more" (DESIGN.md 9.7).
 */
export function RecommendationCard({ rec, api, tabIndex = 0, onFocus, onFeedback, ref }: RecommendationCardProps) {
  const [verdict, setVerdict] = useState<FeedVerdict | null>(null);
  const [whyOpen, setWhyOpen] = useState(false);
  // One request body per verdict, reused by "Try again", so a retry is an idempotent replay.
  const requests = useRef(new Map<FeedVerdict, { key: string; clientTs: string }>());
  const wildcard = rec.slot === "explore";
  const name = `${rec.item.title}${wildcard ? ", wildcard" : ""}`;

  const send = (next: FeedVerdict) => {
    if (verdict === next) return;
    const previous = verdict;
    const request = requests.current.get(next) ?? { key: newIdempotencyKey(), clientTs: new Date().toISOString() };
    requests.current.set(next, request);
    setVerdict(next);
    api
      .postEvent(
        { kind: "feed", item_id: rec.item.id, verdict: next },
        { idempotencyKey: request.key, clientTs: request.clientTs },
      )
      .then(() => onFeedback?.(next))
      .catch((error: unknown) => {
        setVerdict(previous);
        const rateLimited = error instanceof ApiError && error.kind === "rate-limited";
        toast(
          rateLimited
            ? "Too many requests in a short time. Wait a few seconds, then try again."
            : "That reaction didn't save. The connection dropped. Try again.",
          { id: `feed-${rec.item.id}`, action: { label: "Try again", onClick: () => send(next) } },
        );
      });
  };

  const onKeyDown = (e: KeyboardEvent<HTMLElement>) => {
    if (e.target !== e.currentTarget || e.metaKey || e.ctrlKey || e.altKey) return;
    const key = e.key.toLowerCase();
    const action = ACTIONS.find((a) => a.key === key);
    if (action) {
      e.preventDefault();
      send(action.verdict);
    } else if (key === "w") {
      e.preventDefault();
      setWhyOpen(true);
    }
  };

  const done = ACTIONS.find((a) => a.verdict === verdict);

  return (
    <article
      ref={ref}
      tabIndex={tabIndex}
      onFocus={(e) => e.target === e.currentTarget && onFocus?.()}
      onKeyDown={onKeyDown}
      aria-label={name}
      data-rec-tile
      data-testid="rec-card"
      className="group focus-plinth flex flex-col rounded-plinth"
    >
      <div className="relative">
        <Plinth
          item={rec.item}
          sizes={REC_SIZES}
          selected={verdict === "like" || verdict === "save"}
          className={cn(
            "transition-[box-shadow,opacity] duration-(--duration-quick) [@media(hover:hover)]:group-hover:ring-1 [@media(hover:hover)]:group-hover:ring-control-edge [@media(hover:hover)]:group-hover:ring-inset",
            verdict === "dislike" && "opacity-60",
          )}
        >
          {wildcard && <WildcardTag />}
          {done && (
            <span className="absolute top-2 right-2 inline-flex items-center gap-1 rounded-full bg-verdigris px-2 py-0.5 text-caption font-medium text-plinth">
              <Check aria-hidden="true" className="size-3.5" strokeWidth={2} />
              {done.done}
            </span>
          )}
        </Plinth>
      </div>
      <div className="mt-3 flex flex-col gap-0.5">
        <p
          className="line-clamp-2 text-label font-medium text-ink-2 transition-colors [@media(hover:hover)]:group-hover:text-ink"
          title={rec.item.title}
        >
          {rec.item.title}
        </p>
        <p className="text-caption text-ink-3">{categoryLabel(rec.item.category)}</p>
      </div>
      <div
        className="mt-2 flex flex-wrap items-center gap-1 [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:transition-opacity [@media(hover:hover)]:group-focus-within:opacity-100 [@media(hover:hover)]:group-hover:opacity-100"
        data-verdict={verdict ?? undefined}
      >
        {ACTIONS.map(({ verdict: v, label, Icon }) => (
          <Tooltip key={v}>
            <TooltipTrigger asChild>
              <button
                type="button"
                aria-label={label}
                aria-pressed={verdict === v}
                onClick={() => send(v)}
                className={cn(
                  "inline-flex min-h-12 min-w-12 items-center justify-center gap-1.5 rounded-control px-2 text-label font-medium text-ink-2 hover:bg-plinth hover:text-ink [@media(pointer:fine)]:min-h-8 [@media(pointer:fine)]:min-w-8",
                  verdict === v && "bg-verdigris-wash text-verdigris-press",
                )}
              >
                <Icon aria-hidden="true" className="size-4" strokeWidth={1.5} />
                <span className="hidden lg:inline">{label}</span>
              </button>
            </TooltipTrigger>
            <TooltipContent className="bg-scrim text-plinth lg:hidden">{label}</TooltipContent>
          </Tooltip>
        ))}
        <span className="ml-auto pl-1">
          <WhyPopover rec={rec} api={api} open={whyOpen} onOpenChange={setWhyOpen} />
        </span>
      </div>
    </article>
  );
}
