import { cn } from "@/lib/utils";

/** Static `shelf` skeleton: the shimmer is removed on purpose (DESIGN.md 12). */
function Skeleton({ className, ...props }: React.ComponentProps<"div">) {
  return <div data-slot="skeleton" aria-hidden="true" className={cn("rounded-control bg-shelf", className)} {...props} />;
}

export { Skeleton };
