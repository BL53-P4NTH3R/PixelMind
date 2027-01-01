# Week 12: Platform v0 goes live

[DrainSight](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Start the one website that every later build plugs into.

## Read

- [Carion et al. 2026, SAM 3](https://arxiv.org/abs/2511.16719). Look for: what a 'concept prompt' can and cannot express.

## Build

- [ ] Create `platform/`: Next.js front end, FastAPI back end, Postgres, Docker Compose. Reuse patterns from your earlier apps.
- [ ] One flow only: upload a photo, wait, see findings drawn on it.
- [ ] Run inference as a background job so that a slow model never blocks a request.
- [ ] Delete uploads after 24 hours unless the user saves them. Say so on the page.
- [ ] Deploy it, even on a free tier with a small model.

## Done when

A friend on their own phone uploads a photo and gets a result without your help.

**Write down:** Time from upload to result.

**Short week (2 hours):** The flow working on your laptop.

## Notes

Results, surprises, and links to commits go here.
