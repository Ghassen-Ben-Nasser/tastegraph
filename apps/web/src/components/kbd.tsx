import { cn } from "@/lib/utils";

/** Keyboard hint pill. Hidden on coarse pointers, where there is no keyboard to hint at. */
export function Kbd({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <kbd
      aria-hidden="true"
      className={cn(
        "hidden min-w-5 items-center justify-center rounded-full border border-current/40 px-1.5 font-sans text-caption font-medium [@media(pointer:fine)]:inline-flex",
        className,
      )}
    >
      {children}
    </kbd>
  );
}
