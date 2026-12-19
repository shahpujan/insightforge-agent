# InsightForge AI frontend

A local, synthetic demonstration of a multi-agent strategic and market intelligence workspace. Built with the existing Next.js App Router, React, TypeScript, Tailwind CSS, Lucide and Recharts dependencies. No Python backend files are used or modified by the frontend.

## Run in WSL Ubuntu

```bash
cd "/mnt/c/Pujan/AI Engineer cohort/Assignments/Capstone_project/frontend"
export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH"
npm run dev
```

Open http://localhost:3000. Use the existing WSL dependencies; do not run a Windows npm install against this Linux node_modules directory.

```bash
npm run lint
npm run build
npm start
```

Next.js requires a supported Node runtime; the installed Node 22 environment is suitable. No API keys, environment variables or external services are required.

## Pages

- `/`: overview, activity chart, report previews and scheduled topic previews.
- `/brief`: 500-character question, source switches, local PDF selection and validation. PDFs are not uploaded, read or analysed.
- `/progress`: timer, pipeline, specialist states and a simulated error. Click Retry on Student Analytics to complete the sample run. Leaving the page cleans up timers; reopening starts a new simulation.
- `/report`: a fixed synthetic report, citations, source drawer, confidence labels, verification summary, mock Jev scores and searchable evidence.
- `/watchlist`: add, edit, pause/resume, remove and select topics. Changes use React state and last until navigation/reload. Dates and alerts are fixed examples, not active schedules.

## Export and sharing

Markdown downloads a local sample report. PDF uses the browser print dialog: choose Save as PDF. Print styles hide application navigation. The share dialog copies a non-functional `.invalid` URL; read-only access and seven-day expiry are clearly marked as simulated. No public resource or token is created.

All dashboard report preview cards open the same sample report. Brief text and selected file names are stored in sessionStorage solely to display context during the demonstration; the report and pipeline remain fixed demo content.

## Code structure and future integration

- `src/app/`: standard App Router pages, loading/error/not-found states and shared styles.
- `src/components/`: shared shell, panels, badges, native dialog, charts and dashboard.
- `src/lib/types.ts`: small TypeScript interfaces.
- `src/lib/mock-data.ts`: synthetic fixtures.
- `src/lib/services.ts`: mock ResearchService adapter. Replace `start` with a FastAPI POST, `subscribe` with an EventSource/SSE subscription, and `readEvidence` with an evidence endpoint. Return cleanup from subscriptions and handle connection errors/reconnection using event sequence IDs.
- `src/lib/exports.ts`: local Markdown export.

The frontend contains no route-handler backend, authentication, deployment setup or infrastructure. Native dialogs provide focus trapping and Escape dismissal; buttons, labels, keyboard focus indicators, reduced-motion styles and responsive layouts are included.
