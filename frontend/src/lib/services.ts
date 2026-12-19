import type { ResearchStatus, Report, ReportSummary, Source, Uploaded } from './types';

const base = (process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000').replace(/\/+$/, '');
const id = encodeURIComponent;

export type SharedReport = { report_id: string; research_brief: string; markdown_report: string };

export function shareUrl(origin: string, token: string) {
    return origin + '/shared/report#token=' + encodeURIComponent(token);
}

export function uploadErrors(items: Uploaded[]) {
    return items.filter(d => d.status !== 'indexed').map(d => d.filename + ': ' + d.error).join('. ');
}

async function request(path: string, options?: RequestInit) {
    const response = await fetch(base + path, { cache: 'no-store', ...options });
    if (!response.ok) {
        const { detail } = await response.json().catch(() => ({}));
        const message = Array.isArray(detail)
            ? detail.map(item => item.msg || [item.filename, item.error].join(': ')).join('. ')
            : detail;
        throw new Error(message || 'Request failed (HTTP ' + response.status + ')');
    }
    return response;
}

export type WatchItem = {
    watchlist_id: string; topic: string; schedule_frequency: 'daily' | 'weekly';
    is_active: boolean; is_running: boolean; slack_configured: boolean;
    last_run: string | null; next_run: string; last_successful_run_id: string | null;
};
export type WatchAlert = {
    alert_id: string; watchlist_id: string; created_at: string; is_read: boolean;
    added_findings: string[]; removed_findings: string[]; changed_findings: string[];
    current_run_id: string;
};
export const watchlistService = {
    async list(signal: AbortSignal): Promise<{items: WatchItem[]; scheduler_running: boolean}> {
        return (await request('/watchlist', { signal })).json();
    },
    async alerts(signal: AbortSignal): Promise<WatchAlert[]> {
        return (await request('/watchlist/alerts', { signal })).json();
    },
    save(key: string | undefined, fields: Partial<Pick<WatchItem, 'topic' | 'schedule_frequency' | 'is_active'>> & {slack_enabled?: boolean}) {
        return request('/watchlist' + (key ? '/' + id(key) : ''), {
            method: key ? 'PATCH' : 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(fields)
        });
    },
    remove(key: string) {
        return request('/watchlist/' + id(key), {method: 'DELETE'});
    },
    read(key: string) {
        return request('/watchlist/alerts/' + id(key) + '/read', {method: 'PATCH'});
    }
};

type Preferences = {
    selected_sources: ('web_search' | 'uploaded_pdf' | 'prior_report' | 'database')[];
    document_ids: string[]; prior_report_ids: string[];
};

// Keep selections per run in this tab. Never store PDF contents or reuse another run's scope.
const fallback = new Map<string, Preferences>();
export function runPreferences(runId: string): Preferences | undefined {
    if (fallback.has(runId)) return fallback.get(runId);
    try {
        const saved = JSON.parse(sessionStorage.getItem('insightforge-sources:' + runId) || 'null');
        if (Array.isArray(saved?.selected_sources) && saved.selected_sources.length &&
            Array.isArray(saved.document_ids) && Array.isArray(saved.prior_report_ids)) return saved;
    } catch { /* Storage unavailable or invalid. Never default to unrestricted research. */ }
}

export const researchService = {
    async share(runId: string): Promise<{ token: string; expires_in: number }> {
        const response = await request('/reports/' + id(runId) + '/share', { method: 'POST' });
        const data = await response.json();
        if (!data?.token || typeof data.token !== 'string' || !Number.isFinite(data.expires_in) || data.expires_in <= 0)
            throw new Error('Invalid sharing response.');
        return data;
    },
    async sharedReport(fragment: string, signal: AbortSignal): Promise<SharedReport> {
        const token = new URLSearchParams(fragment.slice(1)).get('token');
        if (!token || !/^[\w-]+\.[\w-]+\.[\w-]+$/.test(token))
            throw new Error('The share link is missing or invalid. Ask the sender for a new link.');
        const response = await fetch(base + '/shared/reports', {
            headers: { Authorization: 'Bearer ' + token }, signal, cache: 'no-store', redirect: 'error',
        }).catch(() => { throw new Error('Cannot reach the report service. Please try again later.'); });
        if (response.status === 401) throw new Error('This link is invalid or has expired. Ask the sender for a new link.');
        if (response.status === 404 || response.status === 409) throw new Error('This report is no longer available.');
        if (!response.ok) throw new Error('Unable to load the shared report. Please try again later.');
        const report = await response.json().catch(() => null);
        if (typeof report?.report_id !== 'string' || typeof report.research_brief !== 'string' ||
            typeof report.markdown_report !== 'string' || !report.markdown_report.trim())
            throw new Error('The shared report could not be read.');
        return report;
    },
    async upload(files: File[]): Promise<{ documents: Uploaded[] }> {
        const body = new FormData();
        files.forEach(file => body.append('files', file));
        return (await request('/upload', { method: 'POST', body })).json();
    },
    async start(question: string, preferences: Preferences): Promise<{ run_id: string; status: string; message: string }> {
        const result = await (await request('/research/run', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ...preferences, research_brief: question }),
        })).json();
        try {
            sessionStorage.setItem('insightforge-sources:' + result.run_id, JSON.stringify(preferences));
        } catch {
            fallback.set(result.run_id, preferences);
        }
        return result;
    },
    subscribe(runId: string, onStatus: (s: ResearchStatus) => void, onError: (s: string) => void) {
        const stream = new EventSource(base + '/research/status/' + id(runId));
        const close = () => stream.close();
        stream.onmessage = event => {
            try {
                const data: ResearchStatus = JSON.parse(event.data);
                if (data.status === 'COMPLETE' || data.status === 'CLARIFICATION_REQUIRED' || data.status.endsWith('FAILED')) close();
                onStatus(data);
            } catch {
                close();
                onError('Invalid research status received.');
            }
        };
        stream.onerror = event => {
            close();
            onError(event instanceof MessageEvent ? 'Research status unavailable.' : 'Cannot follow this run. Check the run ID and API connection.');
        };
        return close;
    },
    async history(signal: AbortSignal): Promise<ReportSummary[]> {
        return (await (await request('/reports', { signal })).json()).reports;
    },
    async report(runId: string, signal: AbortSignal): Promise<Report> {
        return (await request('/reports/' + id(runId), { signal })).json();
    },
    async evidence(sourceId: string, signal: AbortSignal): Promise<Source> {
        return (await request('/evidence/' + id(sourceId), { signal })).json();
    },
    async markdown(runId: string) {
        return (await request('/reports/' + id(runId) + '/export/markdown')).blob();
    },
    async pdf(runId: string) {
    return (await request('/reports/' + id(runId) + '/export/pdf')).blob();
    },
};
