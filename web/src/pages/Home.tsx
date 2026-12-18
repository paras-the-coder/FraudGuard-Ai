import { Link } from "react-router-dom";

const PILLARS = [
  {
    title: "What it does",
    body: "Turns claim, incident, policy, customer and vehicle details into a clear fraud probability.",
  },
  {
    title: "Why it helps",
    body: "Claims teams review risky cases before money leaves the business, not after payout.",
  },
  {
    title: "How to use it",
    body: "Open the form, submit a claim, then read the risk score and the signals behind it.",
  },
];

const WORKFLOW = [
  "Enter the claim details",
  "Score the fraud probability",
  "Review the risk drivers",
  "Route to SIU if needed",
];

const CTA =
  "rounded-md bg-navy px-4 py-2.5 text-[13px] font-semibold text-white transition-colors hover:bg-[#172f70] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-navy focus-visible:ring-offset-2 focus-visible:ring-offset-canvas";

export default function Home() {
  return (
    <div className="mx-auto max-w-[820px] py-4 sm:py-10">
      <h1 className="max-w-[22ch] text-pretty text-[27px] font-semibold leading-[1.15] tracking-[-0.02em] sm:text-[34px]">
        FraudGuard AI — pre-claim insurance fraud detection
      </h1>
      <p className="mt-4 max-w-[62ch] text-[14px] leading-relaxed text-muted">
        FraudGuard AI screens insurance claims before payout. It estimates fraud risk and helps
        investigation teams focus on the claims that need a closer look.
      </p>

      <div className="mt-7 flex flex-wrap items-center gap-x-4 gap-y-2">
        <Link to="/predict" className={CTA}>
          Make prediction
        </Link>
        <span className="text-[12px] text-muted">Opens the claim form. Takes about a minute.</span>
      </div>

      <dl className="mt-12 grid gap-6 border-t border-line pt-7 sm:grid-cols-3 sm:gap-0 sm:divide-x sm:divide-line">
        {PILLARS.map((item, index) => (
          <div key={item.title} className={index === 0 ? "sm:pr-6" : "sm:px-6 sm:last:pr-0"}>
            <dt className="text-[13px] font-semibold">{item.title}</dt>
            <dd className="mt-1.5 text-[12.5px] leading-relaxed text-muted">{item.body}</dd>
          </div>
        ))}
      </dl>

      <section className="mt-12">
        <h2 className="text-[15px] font-semibold tracking-tight">How a claim moves through the system</h2>
        <p className="mt-1.5 max-w-[62ch] text-[12.5px] leading-relaxed text-muted">
          One path, scored in one place. Human investigators still decide every high-risk case.
        </p>
        <ol className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4 lg:gap-0">
          {WORKFLOW.map((step, index) => (
            <li
              key={step}
              className="flex items-start gap-3 border-t border-line pt-3 lg:border-t-0 lg:pt-0 lg:pr-5"
            >
              <span className="mt-px text-[11px] font-semibold tabular-nums text-navy">
                {String(index + 1).padStart(2, "0")}
              </span>
              <span className="text-[12.5px] leading-snug">{step}</span>
            </li>
          ))}
        </ol>
      </section>
    </div>
  );
}
