import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { getSessionToken, latestSession } from "@/lib/session-store";
import type { FakeBackend } from "@/test/fake-backend";
import { resetBackend } from "@/test/msw/server";
import { renderWithProviders } from "@/test/render";

import { StartButton } from "../start-button";

const push = vi.fn();
vi.mock("next/navigation", () => ({ useRouter: () => ({ push }), usePathname: () => "/" }));

let backend: FakeBackend;
beforeEach(() => {
  backend = resetBackend();
  push.mockReset();
});

describe("StartButton", () => {
  it("creates an anonymous session, stores the resume token and opens Stage 1", async () => {
    const user = userEvent.setup();
    renderWithProviders(<StartButton />);
    await user.click(screen.getByRole("button", { name: "Start discovering" }));
    await waitFor(() => expect(push).toHaveBeenCalledTimes(1));
    const stored = latestSession();
    expect(stored).not.toBeNull();
    expect(push).toHaveBeenCalledWith(`/s/${stored!.id}/browse`);
    expect(getSessionToken(stored!.id)).toBe(backend.session(stored!.id)!.token);
    // The token never goes into the URL.
    expect(push.mock.calls[0]![0]).not.toContain(stored!.token);
  });

  it("explains a failure inline and lets the person try again", async () => {
    backend.failNext(/^POST \/v1\/sessions$/, 503, 1);
    const user = userEvent.setup();
    renderWithProviders(<StartButton />);
    await user.click(screen.getByRole("button", { name: "Start discovering" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn't start a session. The server didn't respond. Try again.");
    await user.click(screen.getByRole("button", { name: "Start discovering" }));
    await waitFor(() => expect(push).toHaveBeenCalledTimes(1));
  });
});
