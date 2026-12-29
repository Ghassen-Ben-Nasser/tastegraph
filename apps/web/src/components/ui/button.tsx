import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { Slot } from "radix-ui";

import { cn } from "@/lib/utils";

/**
 * shadcn/ui Button re-skinned to DESIGN.md: 6px radius on controls, verdigris primary, outline
 * buttons with a `control-edge` boundary (>= 3:1), weights 500, focus ring from globals.css.
 */
const buttonVariants = cva(
  "inline-flex shrink-0 items-center justify-center gap-2 rounded-control border border-transparent text-label font-medium whitespace-nowrap transition-colors duration-(--duration-instant) ease-(--ease-standard) select-none disabled:pointer-events-none disabled:opacity-50 [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4",
  {
    variants: {
      variant: {
        default: "bg-verdigris text-plinth hover:bg-verdigris-press active:bg-verdigris-press",
        outline: "border-control-edge bg-transparent text-ink-2 hover:bg-plinth hover:text-ink",
        secondary: "bg-shelf text-ink hover:bg-plinth",
        ghost: "text-ink-2 hover:bg-shelf hover:text-ink",
        link: "h-auto px-0 text-verdigris underline-offset-4 hover:underline",
        destructive: "bg-error-wash text-error hover:bg-plinth",
      },
      size: {
        default: "h-10 px-4",
        sm: "h-8 px-3",
        lg: "h-12 px-6 text-body",
        icon: "size-10",
        "icon-sm": "size-8",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  },
);

function Button({
  className,
  variant = "default",
  size = "default",
  asChild = false,
  ...props
}: React.ComponentProps<"button"> &
  VariantProps<typeof buttonVariants> & {
    asChild?: boolean;
  }) {
  const Comp = asChild ? Slot.Root : "button";

  return (
    <Comp
      data-slot="button"
      data-variant={variant}
      data-size={size}
      className={cn(buttonVariants({ variant, size, className }))}
      {...props}
    />
  );
}

export { Button, buttonVariants };
