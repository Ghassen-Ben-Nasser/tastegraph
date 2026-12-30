"use client";

import { Slider } from "radix-ui";
import { useEffect, useId, useState } from "react";

import { explorationWords } from "@/lib/confidence";

/**
 * 0 = stay close to my picks, 1 = show me surprises (`set_exploration`). The value follows the
 * thumb while dragging; the edit is sent once, on release or key commit.
 */
export function ExplorationSlider({
  value,
  disabled,
  onCommit,
}: {
  value: number;
  disabled?: boolean;
  onCommit: (value: number) => void;
}) {
  const explorationLabelId = useId();
  const [local, setLocal] = useState(value);
  const [dragging, setDragging] = useState(false);
  // Follow the server's value whenever the thumb is not held (an edit confirmed or rolled back).
  const [seen, setSeen] = useState(value);
  if (!dragging && seen !== value) {
    setSeen(value);
    setLocal(value);
  }
  useEffect(() => {
    if (!dragging) return;
    const end = () => setDragging(false);
    window.addEventListener("pointerup", end);
    return () => window.removeEventListener("pointerup", end);
  }, [dragging]);

  return (
    <div className="flex flex-col gap-3" data-testid="exploration">
      <div className="flex items-baseline justify-between gap-4">
        <span id={explorationLabelId} className="text-h3 font-semibold text-ink">
          Exploration
        </span>
        <span className="text-label text-ink-2" aria-hidden="true">
          {explorationWords(local).replace(/^./, (c) => c.toUpperCase())}
        </span>
      </div>
      <div className="grid grid-cols-[auto_1fr_auto] items-center gap-4 text-label text-ink-2">
        <span className="hidden sm:inline">Stay close to my picks</span>
        <Slider.Root
          className="relative col-span-3 flex h-12 touch-none items-center select-none sm:col-span-1 sm:h-8"
          min={0}
          max={1}
          step={0.05}
          value={[local]}
          disabled={disabled}
          onPointerDown={() => setDragging(true)}
          onValueChange={(v) => setLocal(v[0] ?? local)}
          onValueCommit={(v) => {
            setDragging(false);
            const next = v[0];
            if (next !== undefined && Math.abs(next - value) > 1e-9) onCommit(next);
          }}
          aria-labelledby={explorationLabelId}
        >
          <Slider.Track className="relative h-1 grow rounded-full bg-hairline ring-1 ring-control-edge">
            <Slider.Range className="absolute h-full rounded-full bg-verdigris" />
          </Slider.Track>
          <Slider.Thumb
            aria-labelledby={explorationLabelId}
            aria-valuetext={`Exploration: ${explorationWords(local)}`}
            className="block size-5 rounded-full bg-plinth ring-2 ring-verdigris focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-verdigris"
            data-testid="exploration-thumb"
          />
        </Slider.Root>
        <span className="hidden sm:inline">Show me surprises</span>
        <span className="sm:hidden">Close to my picks</span>
        <span className="col-start-3 sm:hidden">Surprises</span>
      </div>
    </div>
  );
}
