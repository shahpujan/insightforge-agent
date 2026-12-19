'use client';
import { Suspense, useCallback, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import Link from 'next/link';
import { Download, Share2, ShieldCheck, FileText, Search } from 'lucide-react';
import { PageHeading, Badge, Modal } from '@/components/ui';
import { History, useData } from '@/components/history';
import { researchService, shareUrl } from '@/lib/services';
import { ReportMarkdown, reportSections } from '@/components/report-markdown';
import { downloadMarkdown, downloadPdf } from '@/lib/exports';
import { cleanText, describeSource, evidenceText, webLink } from '@/lib/source-display';
import type { Report, SourceInfo } from '@/lib/types';

export default function ReportPage() {
    return <Suspense fallback={<p>Opening reports…</p>}><Selection/></Suspense>;
}

function Selection() {
    const id = useSearchParams().get('run_id');
    return id ? <Viewer key={id} id={id}/> : <Reports/>;
}

function Reports() {
    const {data, error} = useData(researchService.history);
    return <History reports={data} error={error}/>;
}

function original(url: string) {
    return <a className="text-link" href={url} target="_blank" rel="noopener noreferrer">View original source</a>;
}

function readable(text: string) {
    return text.split(/(https?:\/\/[^\s<>"\]]+)/gi).map((part,i) => {
        const url = webLink(part);
        return url ? <span key={i}>{original(url.href)}</span> : cleanText(part);
    });
}

function EvidenceDrawer({id, saved, close}: {id: string; saved?: SourceInfo; close: () => void}) {
    const {data, error} = useData(useCallback((signal: AbortSignal) => researchService.evidence(id, signal), [id]));
    const info = describeSource(saved, data);
    return <Modal title="Source detail" drawer onClose={close}>
        <div style={{overflowWrap:'anywhere'}}>
            <Badge tone="violet">{info.type}</Badge>
            <h2 className="drawer-title">{info.title}</h2>
            <dl className="source-details">
                {info.publisher && <div><dt>Publisher / domain</dt><dd>{info.publisher}</dd></div>}
                {info.published && <div><dt>Published</dt><dd>{info.published}</dd></div>}
                {info.credibility && <div><dt>Credibility score</dt><dd>{info.credibility}</dd></div>}
                {info.page && <div><dt>Page</dt><dd>{info.page}</dd></div>}
                {info.section && <div><dt>Section</dt><dd>{info.section}</dd></div>}
            </dl>
            {info.url && <p>{original(info.url)}</p>}
            <h3>Original evidence</h3>
            {error ? <p className="error-message" role="alert">{readable(error)}</p>
                : !data ? <p role="status">Loading evidence…</p>
                : <blockquote style={{whiteSpace:'pre-wrap'}}>{readable(evidenceText(data.content))}</blockquote>}
        </div>
    </Modal>;
}

function Viewer({id}: {id: string}) {
    const {data, error} = useData(useCallback((signal: AbortSignal) => researchService.report(id, signal), [id]));
    if (error) return <div className="empty-state"><p role="alert">{error}</p><Link href="/report">View available reports</Link></div>;
    return data ? <DocumentView report={data}/> : <p role="status">Loading report…</p>;
}

function ShareReport({runId}: {runId: string}) {
    const [link, setLink] = useState('');
    const [expiry, setExpiry] = useState('');
    const [pending, setPending] = useState(false);
    const [error, setError] = useState('');
    const [copyStatus, setCopyStatus] = useState('');

    async function share() {
        setPending(true);
        setError('');
        setCopyStatus('');
        try {
            const {token, expires_in} = await researchService.share(runId);
            setExpiry(new Date(Date.now() + expires_in * 1000).toLocaleString());
            setLink(shareUrl(window.location.origin, token));
        } catch {
            setError('Could not create a share link. Check that the report is complete and try again.');
        } finally {
            setPending(false);
        }
    }

    async function copy() {
        try {
            await navigator.clipboard.writeText(link);
            setCopyStatus('Link copied.');
        } catch {
            setCopyStatus('Select the link above and copy it manually.');
        }
    }

    return <>
        <button className="button primary" disabled={pending} onClick={share}>
            <Share2 size={16}/>{pending ? 'Creating link…' : 'Share report'}
        </button>
        {(link || error) && <Modal title="Share report" onClose={() => { setLink(''); setError(''); }}>
            {error ? <p className="error-message" role="alert">{error}</p> : <>
                <p className="dialog-copy">Anyone with this link can read this report for 7 days. Expires {expiry}.</p>
                <input type="text" aria-label="Read-only share link" readOnly value={link} onFocus={e => e.target.select()}/>
                <button className="button primary" onClick={copy}>Copy link</button>
                <p role="status" className="micro-copy">{copyStatus}</p>
            </>}
        </Modal>}
    </>;
}

function DocumentView({report}: {report: Report}) {
    const [source, open] = useState('');
    const [query, search] = useState('');
    const [filter, select] = useState('All');
    const [exportError, setError] = useState('');
    const [busy, setBusy] = useState<'markdown' | 'pdf' | null>(null);
    const summary = report.verification_summary;
    const checks = report.fact_checker_output?.verification_results ?? summary?.unverified_claims ?? [];
    const lookup = report.writer_output?.evidence_lookup ?? {};
    const structured = report.writer_output?.structured_report;
    const claims = [...(structured?.executive_summary ?? []), ...(structured?.sections ?? []).flatMap(s => s.claims)];
    const ids = new Set(report.source_ids);
    const provenance: Record<string, SourceInfo> = Object.assign({}, ...Object.values(lookup).map(e => e.source_provenance));
    function references(keys: string[]) {
        return [...new Set(keys.flatMap(key => {
            const e = lookup[key];
            return e ? [e.primary_source_id, ...e.supporting_source_ids ?? [], ...e.conflicting_source_ids ?? [],
                ...(e.source_evidence ?? []).map(ref => ref.source_id)] : [];
        }).filter(Boolean))];
    }
    references(Object.keys(lookup)).forEach(id => ids.add(id));
    checks.forEach(c => c.source_ids?.forEach(id => ids.add(id)));
    const sources = Array.from(ids, (id,i) => ({ id, index: i+1, ...describeSource(provenance[id]) }));
    function citations(keys: string[]) {
        const selected = new Set(keys);
        return sources.filter(s => selected.has(s.id)).map(s =>
            <button key={s.id} className="citation" title={s.title} onClick={() => open(s.id)}>[{s.index}]</button>);
    }
    const visible = sources.filter(s => (filter === 'All' || s.type === filter) &&
        (s.title + ' ' + s.details).toLowerCase().includes(query.toLowerCase()));
    const sections = reportSections(report.markdown_report);
    const failed = report.research_results?.filter(t => t.success === false) ?? [];
    const missing = report.synthesis_metadata?.failed_sources?.length ?? 0;

    async function download(format: 'markdown' | 'pdf') {
        setBusy(format);
        setError('');
        try {
            const save = format === 'pdf' ? downloadPdf : downloadMarkdown;
            await save(report.run_id);
        } catch (e) {
            setError(e instanceof Error ? e.message : 'Download failed');
        } finally {
            setBusy(null);
        }
    }

    return <>
        <div className="report-toolbar">
            <PageHeading eyebrow={'RESEARCH REPORT · ' + report.run_id} title="From signals to strategic perspective." description="Review findings, claims and original evidence."/>
            <div className="toolbar-actions">
                <button className="button" disabled={!!busy} onClick={() => download('markdown')}><Download size={16}/>{busy === 'markdown' ? 'Downloading…' : 'Markdown'}</button>
                <button className="button" disabled={!!busy} onClick={() => download('pdf')}><Download size={16}/>{busy === 'pdf' ? 'Downloading…' : 'PDF'}</button>
                <ShareReport runId={report.run_id}/>
            </div>
        </div>
        {exportError && <p role="alert" className="error-message">{exportError}</p>}
        <div className="demo-banner"><Link className="text-link" href="/report">All reports</Link></div>
        {(failed.length > 0 || missing > 0) && <p className="unverified-callout">Partial evidence · {failed.length} failed tasks · {missing} failed sources. Review gaps and limitations.</p>}
        <div className="report-layout">
            <aside className="toc"><span className="nav-label">IN THIS REPORT</span>
                {sections.map((s,i) => <a key={i} href={'#section-' + i}>{cleanText(s.title).replace(/https?:\/\/\S+/gi, 'Source')}</a>)}
                <a href="#verification">Fact checking</a><a href="#evidence">Evidence explorer</a>
                <div className="toc-meta"><ShieldCheck size={20}/><p>Select a numbered citation to inspect the original evidence.</p></div>
            </aside>
            <article className="report-document" style={{overflowWrap:'anywhere'}}>
                <div className="report-cover"><Badge tone="violet">RESEARCH BRIEF</Badge>
                    <h1>{report.research_brief}</h1><div className="report-byline">{sources.length} sources</div>
                </div>
                <ReportMarkdown sections={sections} renderText={readable} citations={line => {
                    const claim = claims.find(c => line.startsWith(c.statement));
                    return claim ? citations(references(claim.evidence_ids)) : null;
                }}/>
                <section id="verification" className="report-section"><h2>Fact-checking summary</h2>
                    {summary?.total_checked ? <div className="verification-strip"><ShieldCheck size={21}/>
                        <strong>{summary.passed} of {summary.total_checked} passed {summary.pass_rate != null && '(' + summary.pass_rate + '%)'}</strong>
                        <Badge tone="amber">{summary.failed} flagged</Badge></div> : <p>No verification summary available.</p>}
                    {checks.map(c => <div key={c.claim_id} className="claim-row">
                        <Badge tone={c.status === 'VERIFIED' ? 'green' : 'amber'}>{c.status}</Badge>
                        <div>{readable(c.statement)} {citations(c.source_ids ?? references(c.evidence_ids))}
                            {c.reason && !/similarity/i.test(c.reason) && <p className="muted">{readable(c.reason)}</p>}</div>
                    </div>)}
                </section>
                <section id="evidence" className="report-section"><h2>Evidence explorer</h2>
                    <div className="search-field"><Search size={17}/><input aria-label="Search evidence" placeholder="Search evidence…" value={query} onChange={e => search(e.target.value)}/></div>
                    <div className="filter-tabs">{['All', ...new Set(sources.map(s => s.type))].map(t =>
                        <button key={t} aria-pressed={filter === t} className={filter === t ? 'selected' : ''} onClick={() => select(t)}>{t}</button>)}</div>
                    {visible.map(s => <button key={s.id} className="evidence-row" onClick={() => open(s.id)}>
                        <FileText size={21}/><div><strong>[{s.index}] {s.title}</strong><small>{s.details}</small></div></button>)}
                    {!visible.length && <p className="empty-state">No matching evidence.</p>}
                </section>
            </article>
        </div>
        {source && <EvidenceDrawer key={source} id={source} saved={provenance[source]} close={() => open('')}/>}
    </>;
}




