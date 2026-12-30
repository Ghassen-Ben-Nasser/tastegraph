import { redirect } from "next/navigation";

/** DESIGN.md 9.9 names `/lab/evaluation`; the page lives at `/evaluation`. */
export default function LabEvaluationRedirect() {
  redirect("/evaluation");
}
