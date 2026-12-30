import { render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import Home from "@/app/page";
import { saveSession } from "@/lib/session-store";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders } from "@/test/render";

import { SiteFooter } from "../../site-footer";
import { pickSalonItems, SALON_SIZE, SalonHang } from "../salon-hang";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/" }));

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend();
});

describe("Landing", () => {
  it("leads with the value proposition and one primary action, no sign-up", () => {
    renderWithProviders(<Home />);
    expect(screen.getByRole("heading", { level: 1, name: "Taste, without the adjectives." })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start discovering" })).toBeInTheDocument();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
    expect(screen.queryByText(/resume/i)).not.toBeInTheDocument();
  });

  it("offers to resume when a session is stored in this browser", () => {
    saveSession("00000000-0000-4000-8000-00000000abcd", "t".repeat(40));
    renderWithProviders(<Home />);
    expect(screen.getByRole("link", { name: "Resume where you left off" })).toHaveAttribute(
      "href",
      "/s/00000000-0000-4000-8000-00000000abcd",
    );
  });

  it("hangs one piece per cluster from the catalog map", async () => {
    const map = backend.getCatalogMap().body;
    if (!("item_ids" in map)) throw new Error("map");
    const picked = pickSalonItems(map);
    expect(picked).toHaveLength(SALON_SIZE);
    const clusters = picked.map((p) => map.cluster[map.item_ids.indexOf(p.id)]);
    expect(new Set(clusters).size).toBe(SALON_SIZE);

    render(<SalonHang />);
    expect(await screen.findByRole("img", { name: "A selection of pieces from the catalog" })).toBeInTheDocument();
    await waitFor(() => expect(document.querySelectorAll("picture img").length).toBeGreaterThan(0));
  });

  it("UX-01: renders no empty frames when the catalog map is unavailable", async () => {
    backend.failNext(/^GET \/v1\/catalog\/map$/, 404, 1);
    render(<SalonHang />);
    await waitFor(() => expect(backend.log.some((r) => r.path.startsWith("/v1/catalog/map"))).toBe(true));
    // Give the rejected fetch a tick to settle, then: no hang, no blank plinths.
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.queryByRole("img", { name: "A selection of pieces from the catalog" })).not.toBeInTheDocument();
    expect(document.querySelectorAll(".bg-plinth")).toHaveLength(0);
    expect(document.querySelectorAll("[data-testid=plinth]")).toHaveLength(0);
  });
});

describe("SiteFooter", () => {
  it("credits ABO under CC BY 4.0 with links", () => {
    render(<SiteFooter />);
    expect(screen.getByRole("link", { name: "Amazon Berkeley Objects (ABO) dataset" })).toHaveAttribute(
      "href",
      "https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html",
    );
    expect(screen.getByRole("link", { name: "CC BY 4.0" })).toHaveAttribute(
      "href",
      "https://creativecommons.org/licenses/by/4.0/",
    );
    expect(screen.getByText(/not affiliated with the dataset's publishers/)).toBeInTheDocument();
    // The credit line the dataset's README asks for (DATA_LICENSE.md, P6C-10).
    expect(screen.getByText(/Credit for the data, including all images: Amazon\.com\./)).toBeInTheDocument();
  });
});
