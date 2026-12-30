/**
 * Runtime configuration. `NEXT_PUBLIC_*` values are inlined by `next build`, so in Docker they are
 * build args (see infra/docker-compose.yml), not runtime env.
 */
const DEFAULT_API_URL = "http://localhost:8000";

function trimSlash(url: string): string {
  return url.replace(/\/+$/, "");
}

export const API_URL = trimSlash(process.env.NEXT_PUBLIC_API_URL || DEFAULT_API_URL);

/**
 * Base for media URLs that the API returns as root-relative paths (`/images/...`). ADR-0008 has
 * the API return absolute URLs built from its MEDIA_BASE_URL; this only covers relative ones.
 */
export const MEDIA_URL = trimSlash(process.env.NEXT_PUBLIC_MEDIA_URL || API_URL);

/** Link to the dataset home page, as recorded in DATA_LICENSE.md. */
export const ABO_HOME_URL = "https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html";
export const CC_BY_URL = "https://creativecommons.org/licenses/by/4.0/";
/** Set once the repository is public; the footer links DATA_LICENSE.md there. */
export const REPO_URL = process.env.NEXT_PUBLIC_REPO_URL ? trimSlash(process.env.NEXT_PUBLIC_REPO_URL) : null;

/**
 * The diversity (MMR weight) the product serves recommendations at: the API's default for
 * `GET /recommendations` (OpenAPI `diversity` default 0.3), which the web never overrides, and the
 * Lab's compare value. The Evaluation page states the report's measurement diversity against it
 * (review COR-04).
 */
export const SERVED_DIVERSITY = 0.3;
