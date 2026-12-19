import type { SourceInfo } from './types';

const labels: Record<string, string> = {
    prior_report: 'Prior report',
    web: 'Web', website: 'Web', web_search: 'Web',
    pdf_chunk: 'PDF', uploaded_pdf: 'PDF', pdf: 'PDF', document: 'Document',
    database: 'Database', sql: 'Database', entity_graph: 'Entity graph',
};

// The resolver uses 16-character chunk IDs and 32-character source IDs.
export function cleanText(text: string) {
    return text.replace(/\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}-(?=\S+\.pdf)/gi, '')
        .replace(/\b(?:[a-f0-9]{32}|[a-f0-9]{16})\b/gi, 'Source');
}

export function webLink(value: unknown) {
    if (typeof value !== 'string' || !/^https?:\/\//i.test(value)) return;
    try {
        const url = new URL(value);
        if (!url.username && !url.password) return url;
    } catch { /* Ignore malformed source links. */ }
}

function label(value: unknown) {
    if (typeof value !== 'string') return;
    const text = value.trim();
    if (!text || /https?:\/\/|^(unknown|n\/a|null|none)$/i.test(text)) return;
    return cleanText(text);
}

function fileTitle(path: string) {
    let name = path.split(/[\\/]/).pop() || '';
    try { name = decodeURIComponent(name); } catch { return; }
    return label(cleanText(name).replace(/\.pdf$/i, '').replace(/[-_]+/g, ' '));
}

export function describeSource(saved?: SourceInfo, live?: SourceInfo) {
    const meta = { ...saved?.metadata };
    for (const [key, value] of Object.entries(live?.metadata ?? {})) {
        if (value != null && value !== '') meta[key] = value;
    }
    const type = labels[live?.source_type || saved?.source_type || ''] || 'Source';
    const url = webLink(meta.url) || webLink(meta.canonical_url) || webLink(meta.title) || webLink(meta.source);
    const publisher = label(meta.publisher) || label(meta.domain) || url?.hostname.replace(/^www\./, '');
    const filename = meta.source_filename || meta.filename || meta.source;
    const file = typeof filename === 'string' && !webLink(filename) ? fileTitle(filename) : undefined;
    const rawTitle = label(meta.title) || label(saved?.metadata?.title);
    const title = (rawTitle && /\.pdf$/i.test(rawTitle) ? fileTitle(rawTitle) : rawTitle) || label(meta.dataset) || label(meta.table_name) || file
        || (url && /\.pdf$/i.test(url.pathname) && fileTitle(url.pathname))
        || publisher || (type === 'Database' ? 'Database query results' : type === 'Source' ? 'Untitled source' : type);
    const date = label(meta.published_date);
    const published = date && Number.isFinite(Date.parse(date)) && date.length > 7
        ? new Date(date).toLocaleDateString('en-AU', {day:'numeric', month:'short', year:'numeric', timeZone:'UTC'}) : date;
    const score = meta.credibility_score;
    const credibility = (typeof score === 'number' || (typeof score === 'string' && score.trim())) && Number.isFinite(Number(score))
        ? String(Number(score)) : undefined;
    const details = [type, publisher, published]
        .filter(value => value && value !== title).join(' · ');
    return { title, type, publisher, published, credibility, details, url: url?.href,
        page: typeof meta.page === 'number' ? String(meta.page) : label(meta.page), section: label(meta.section) };
}

export function evidenceText(content: unknown) {
    if (typeof content === 'string') return content;
    return JSON.stringify(content, (key, value) =>
        /^(?:.*_)?(?:source|chunk|graph|document)_ids?$/i.test(key) ? undefined : value, 2) ?? '';
}


