'use client';
import { Suspense, useEffect, useState } from 'react';
import { useRouter, useSearchParams } from 'next/navigation';
import Link from 'next/link';
import { BrainCircuit, Check, LoaderCircle, Terminal, Globe, Database, Network, FileText } from 'lucide-react';
import { Badge, PageHeading, Panel } from '@/components/ui';
import { researchService, runPreferences } from '@/lib/services';
import { estimateResearch, remainingTime, taskEstimate } from '@/lib/research-eta';
import type { ResearchStatus } from '@/lib/types';

const stages = ['Planner', 'Researcher', 'Synthesis', 'Writer', 'Fact Checker'];
function stageProgress(status: string) {
    const current = ['PLAN', 'RESEARCH', 'SYNTH', 'WRIT', 'FACT'].findIndex(prefix => status.startsWith(prefix));
    // Fact checking can finish before the report is saved. Only COMPLETE fills the bar.
    const finished = status.endsWith('_COMPLETED') || status.endsWith('_PARTIAL');
    const completed = status === 'COMPLETE' ? stages.length
        : current < 0 ? 0 : Math.min(current + Number(finished), stages.length - 1);
    return { current, completed };
}
const icons = { web_search: Globe, database: Database, entity_extraction: Network, uploaded_pdf: FileText };
const label = (value: string) => value.replaceAll('_', ' ').toLowerCase();

export default function ProgressPage() {
    return <Suspense fallback={<p>Opening research…</p>}><Selection/></Suspense>;
}

function Selection() {
    const id = useSearchParams().get('run_id');
    const router = useRouter();
    useEffect(() => {
        try {
            if (id) sessionStorage.setItem('insightforge-run', id);
            else {
                const saved = sessionStorage.getItem('insightforge-run');
                if (saved) router.replace('/progress?run_id=' + encodeURIComponent(saved));
            }
        } catch { /* The URL still works when storage is disabled. */ }
    }, [id, router]);
    return id ? <Progress key={id} id={id}/> : <div className="empty-state">No run selected. <Link className="text-link" href="/brief">Start a brief</Link></div>;
}

function Clarification({run}: {run: ResearchStatus}) {
    const router = useRouter();
    const [brief, setBrief] = useState(run.research_brief);
    const [preferences] = useState(() => runPreferences(run.run_id));
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const revised = brief.trim();
    const ready = revised && revised !== run.research_brief.trim() && !busy;

    async function submit() {
        if (!ready || !preferences) return;
        setBusy(true);
        setError('');
        try {
            const {run_id} = await researchService.start(revised, preferences);
            router.push('/progress?run_id=' + encodeURIComponent(run_id));
        } catch (err) {
            setError(err instanceof Error ? err.message : 'Unable to start research.');
        } finally {
            setBusy(false);
        }
    }

    return <Panel title={run.clarification_question || 'Please add more detail to your brief.'}
        action={<Link className="text-link" href="/brief">New brief</Link>}>
        {preferences ? <>
            <label className="field-label" htmlFor="revision">Revise your research question</label>
            <textarea id="revision" rows={4} maxLength={500} disabled={busy} value={brief}
                onChange={e => setBrief(e.target.value)}/>
            <div className="field-help"><span>A new run will reuse your selected sources, including any indexed PDFs and prior reports.</span>
                <span>{brief.length}/500</span></div>
            {error && <p className="error-message" role="alert">{error}</p>}
            <button className="button primary" disabled={!ready} onClick={submit}>
                {busy ? 'Starting research…' : 'Start revised research'}
            </button>
        </> : <p>Source selections are unavailable in this tab. Return to the original tab or start a new brief and select your sources.</p>}
    </Panel>;
}

function RunTimer({run}: {run: ResearchStatus}) {
    const [now, setNow] = useState(() => Date.now());
    const [sources] = useState(() => runPreferences(run.run_id));
    useEffect(() => {
        const timer = window.setInterval(() => setNow(Date.now()), 1000);
        return () => window.clearInterval(timer);
    }, []);

    // Use the original start time across refreshes and the actual plan once available.
    const start = Date.parse(run.created_at.replace(' ', 'T'));
    if (!Number.isFinite(start)) return null;
    const seconds = Math.max(0, Math.floor((now - start) / 1000));
    const estimate = run.tasks.length ? taskEstimate(run.tasks.length) : sources && estimateResearch(
        run.research_brief, sources.selected_sources, sources.document_ids.length, sources.prior_report_ids.length);
    return <div className="elapsed">
        Elapsed {Math.floor(seconds / 60)}:{String(seconds % 60).padStart(2)} · {estimate ? remainingTime(estimate, seconds) : 'Estimating remaining time…'}
    </div>;
}

function Progress({id}: {id: string}) {
    const router = useRouter();
    const [run, setRun] = useState<ResearchStatus>();
    const [log, setLog] = useState<ResearchStatus[]>([]);
    const [error, setError] = useState('');
    const [attempt, retry] = useState(0);
    useEffect(() => researchService.subscribe(id, next => {
        setRun(next);
        setLog(prev => prev.at(-1)?.status === next.status ? prev : [...prev, next]);
        if (next.status === 'COMPLETE') router.replace('/report?run_id=' + encodeURIComponent(next.run_id));
    }, setError), [id, router, attempt]);

    const status = run?.status || '';
    const failed = status.endsWith('FAILED');
    const clarify = status === 'CLARIFICATION_REQUIRED';
    const partial = status.endsWith('_PARTIAL');
    const stageStatus = status.startsWith('OUTPUT_') ? 'FACT_CHECK_COMPLETED'
        : status === 'FAILED' ? log.findLast(entry => entry.status !== 'FAILED')?.status || '' : status;
    const { current, completed } = stageProgress(stageStatus);
    const tasks = run?.tasks || [];
    const finished = tasks.filter(t => ['completed','failed'].includes(t.status)).length;
    return <>
        <PageHeading eyebrow={'RESEARCH RUN · ' + id} title={failed ? 'Research failed' : clarify ? 'Clarification required' : status === 'COMPLETE' ? 'Opening your report…' : 'Many perspectives. One clear answer.'}
            description="Follow the stages and specialist tasks for this brief."
            action={<Badge tone={error || failed || partial || clarify ? 'amber' : 'violet'}>{error ? 'Disconnected' : label(status) || 'Connecting…'}</Badge>}/>
        {error && <p role="alert" className="error-message">{error} <button className="text-link" onClick={() => {setError(''); retry(n => n + 1);}}>Reconnect</button></p>}
        {!run && !error && <p role="status">Loading research progress…</p>}
        {run && <>
        <div className="brief-summary"><BrainCircuit size={23}/><div><small>RESEARCH QUESTION</small><strong>{run.research_brief}</strong></div></div>
        {clarify && <Clarification run={run}/>}
        {failed && <div className="active-banner"><div><strong>{run.error_message || run.clarification_question || 'The run stopped before a report was ready.'}</strong>
            <p>Start a new brief to try again.</p></div><Link className="button" href="/brief">New brief</Link></div>}
        {(partial || tasks.some(t => t.status === 'failed')) && <p className="demo-banner">Some evidence may be missing. Review the task results and any report limitations.</p>}
        <Panel title="Research stages" action={<span className="elapsed">Updated {new Date(run.updated_at).toLocaleString()}</span>}>
            {!error && !failed && !clarify && status !== 'COMPLETE' && <RunTimer run={run}/>}
            <div className="progress-label">{completed} of {stages.length} stages completed · {Math.round(completed / stages.length * 100)}%</div>
            <progress aria-label="Research stages" max={stages.length} value={completed}/>
            <div className="pipeline">{stages.map((name, i) => {
                const state = status === 'COMPLETE' ? 'Done' : clarify ? (i === 0 ? 'Clarify' : 'Stopped')
                    : i === current && partial ? 'Partial' : i < completed ? 'Done'
                    : current < 0 || i > current ? (failed ? 'Stopped' : 'Queued')
                    : status.startsWith('OUTPUT_') ? 'Done' : failed ? 'Failed'
                    : status === 'FACT_CHECK_COMPLETED' ? 'Finalizing' : 'Running';
                return <div key={name} className={'stage ' + state.toLowerCase()}>
                    <span className="stage-symbol">{state === 'Done' ? <Check size={19}/> : state === 'Running' && !error ? <LoaderCircle className="spin" size={19}/> : <BrainCircuit size={19}/>}</span>
                    <strong>{name}</strong><Badge tone={state === 'Done' ? 'green' : state === 'Running' ? 'violet' : 'neutral'}>{state}</Badge>
                </div>;
            })}</div>
        </Panel>
        <div className="progress-grid">
            <Panel title="Specialist team" subtitle={tasks.length ? `${finished} of ${tasks.length} tasks finished` : 'Tasks recorded for this run'}>
                <div className="specialists">{!tasks.length && <p>No tasks recorded.</p>}
                {tasks.map(t => {
                    const Icon = icons[t.source_type as keyof typeof icons] || BrainCircuit;
                    return <div className="specialist" key={t.task_id}><Icon size={21}/><div>
                        <strong>{t.task_id} · {label(t.source_type)}</strong><small>{t.query}</small>
                        <small>Priority {t.priority} · {t.time_horizon}</small></div>
                        <Badge tone={t.status === 'failed' ? 'amber' : t.status === 'completed' ? 'green' : 'violet'}>{label(t.status)}</Badge></div>;
                })}</div>
            </Panel>
            <section className="terminal"><div className="terminal-heading"><Terminal size={17}/><strong>Stage updates</strong></div>
                <div className="terminal-log" role="log">{log.map((r,i) => <div key={i}><span>[{i+1}]</span><b>{new Date(r.updated_at).toLocaleTimeString()}</b><p>{label(r.status)}</p></div>)}</div>
            </section>
        </div></>}
    </>;
}
