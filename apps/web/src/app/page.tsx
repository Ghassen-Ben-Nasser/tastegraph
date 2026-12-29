import { ResumeLink } from "@/components/landing/resume-link";
import { SalonHang } from "@/components/landing/salon-hang";
import { StartButton } from "@/components/session/start-button";
import { SiteHeader } from "@/components/site-header";

const STEPS = [
  { title: "Browse", body: "React to one piece at a time: like it, pass on it, or say you're not sure." },
  { title: "Compare", body: "Choose between two pieces side by side, or keep both." },
  { title: "Pick", body: "Pick any you love from a grid of nine, or none of them." },
] as const;

export default function Home() {
  return (
    <>
      <SiteHeader actions={<ResumeLink label="Resume" />} />
      <main id="main" className="mx-auto w-full max-w-[1280px] flex-1 px-5 sm:px-8 lg:px-16">
        <section className="group grid items-center gap-12 pt-10 pb-24 lg:grid-cols-12 lg:gap-8 lg:pt-20 lg:pb-32">
          {/* Full width until the salon hang has pieces to show; then the classic 5 + 6 split. */}
          <div className="lg:col-span-9 lg:group-has-[[data-salon]]:col-span-5">
            <h1 className="font-serif text-display font-normal tracking-[-0.01em] text-ink">
              Taste, without the adjectives.
            </h1>
            <p className="mt-6 max-w-[52ch] text-body text-ink-2">
              React to pieces of furniture. Tastegraph learns what you&apos;re drawn to from your choices alone,
              then shows you a map of your taste that you can edit.
            </p>
            <div className="mt-10 flex flex-col gap-4 sm:flex-row sm:items-start sm:gap-6">
              <StartButton />
              <div className="flex items-center gap-6 sm:h-12">
                <ResumeLink />
                <a
                  href="#how-it-works"
                  className="rounded-control text-label font-medium text-ink-2 underline-offset-4 hover:text-ink hover:underline"
                >
                  How it works
                </a>
              </div>
            </div>
          </div>
          <SalonHang className="lg:col-span-6 lg:col-start-7" />
        </section>

        <section id="how-it-works" aria-labelledby="how-heading" className="border-t border-hairline py-16 lg:py-24">
          <h2 id="how-heading" className="text-h3 font-semibold text-ink">
            How it works
          </h2>
          <p className="mt-2 max-w-[66ch] text-body text-ink-2">
            Three short stages, then your profile. No sign-up, and no words needed.
          </p>
          <ol className="mt-10 grid gap-10 sm:grid-cols-3 sm:gap-8">
            {STEPS.map((step, i) => (
              <li key={step.title} className="flex max-w-[36ch] flex-col gap-2">
                <span aria-hidden="true" className="text-label font-medium text-ink-3">
                  {i + 1}
                </span>
                <h3 className="text-h3 font-semibold text-ink">{step.title}</h3>
                <p className="text-body text-ink-2">{step.body}</p>
              </li>
            ))}
          </ol>
        </section>
      </main>
    </>
  );
}
