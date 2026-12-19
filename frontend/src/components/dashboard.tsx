'use client';
import { watchlistService } from '@/lib/services';
import Link from 'next/link';
import { Plus, FileText, Layers, ShieldCheck, Clock3, CalendarDays, Sparkles, Radio, Eye, TriangleAlert, ChevronRight } from 'lucide-react';
import { Panel, Badge, PageHeading } from './ui';
import { ActivityChart } from './charts';
import { History, useData } from './history';
import { researchService } from '@/lib/services';
export function Dashboard() {
    const { data: reports, error } = useData(researchService.history);
    const { data: watchlist, error: watchError } = useData(watchlistService.list);
    const scheduled = watchlist?.items.filter(t => t.is_active)
        .sort((a, b) => Date.parse(a.next_run) - Date.parse(b.next_run));
    const watchStatus = watchError ? 'Watchlist unavailable' : !watchlist ? 'Loading…'
        : watchlist.scheduler_running ? scheduled?.length + ' active topics' : 'Scheduler off';
    const summaries = reports?.flatMap(r => r.verification_summary?.total_checked ? [r.verification_summary] : []);
    const total = summaries?.reduce((n,s) => n + (s.total_checked ?? 0),0);
    const passed = summaries?.reduce((n,s) => n + (s.passed ?? 0),0);
    const failed = summaries?.reduce((n,s) => n + (s.failed ?? 0),0);
    const rate = total ? Math.round((passed ?? 0) / total * 1000) / 10 : null;
    return <>
    <div className="dashboard-welcome">
    <PageHeading eyebrow="YOUR INTELLIGENCE, CONNECTED" title="A clearer view of what’s next." description="Welcome back, Alex. Here’s what’s happening in your research workspace." action={<Link href="/brief" className="button primary">
        <Plus size={17}/>New brief</Link>}/>
    <div className="overview-meta">
    <span>
    <CalendarDays size={15}/> Completed research</span>
    <Badge tone="violet">Higher education workspace</Badge>
    </div>
    </div>
    <div className="status-notices" aria-label="Research status overview">
        <Link href="/progress" className="status-notice running-notice">
            <span className="notice-icon"><Radio size={18} /></span>
            <div><strong>Research progress</strong><small>Open the last run in this tab</small></div>
            <ChevronRight size={16} />
        </Link>
        <Link href="/watchlist" className="status-notice watch-notice">
            <span className="notice-icon"><Eye size={18} /></span>
            <div><strong>Watchlist</strong><small>{watchStatus}</small></div>
            <ChevronRight size={16} />
        </Link>
        <Link href="/report" className="status-notice review-notice">
            <span className="notice-icon"><TriangleAlert size={18} /></span>
            <div><strong>Fact checking</strong><small>{failed ?? "—"} claims flagged across reports</small></div>
            <ChevronRight size={16} />
        </Link>
    </div>
    <div className="stats-grid">
        {[{ label: 'Research reports', value: reports?.length, note: 'Saved reports', icon: FileText }, { label: 'Claims checked', value: total, note: 'FactChecker results', icon: Layers }, { label: 'Claims verified', value: passed, note: 'Passed checks', icon: ShieldCheck }, { label: 'Needs review', value: failed, note: 'Failed checks', icon: Clock3 }].map(({ label, value, note, icon: Icon }) => <div className="stat-card" key={label}>
        <div className="stat-top">
        {label}
        <Icon size={17}/>
        </div>
        <div className="stat-value">
        {value ?? '—'}
        </div>
        <small className={note.startsWith('+') ? 'positive' : ''}>
        {note}
        </small>
        </div>)}
    </div>
    <div className="dashboard-grid">
    <Panel title="Research activity" subtitle="Claims checked per report" action={<Badge>Up to 7 reports</Badge>}>
    {reports?.length && total ? <ActivityChart reports={reports.slice(0,7)}/> : <p>{error || (reports ? 'No verification data.' : 'Loading activity…')}</p>}
    </Panel>
    <Panel title="Evidence you can trust" subtitle="Verification across completed reports">
    <div className="verification-score">
    <div className="score-ring">
    <svg className="score-ring-art" viewBox="0 0 100 100" aria-hidden="true" fill="none">
        <circle cx="50" cy="50" r="46" stroke="var(--accent-soft)" strokeWidth="7" />
        <circle cx="50" cy="50" r="46" stroke="var(--accent)" strokeWidth="7" pathLength="100" strokeDasharray={(rate ?? 0) + ' 100'} />
    </svg>
    <strong>{rate == null ? '—' : rate + '%'}
    </strong>
    <small>verified</small>
    </div>
    <div>
    <Badge tone="green">
    <ShieldCheck size={13}/>FactChecker</Badge>
    <p>Pass rate for checked claims.</p>
    </div>
    </div>
    <div className="verification-row">
    <span>
    <i className="dot green-dot"/>Verified claims</span>
    <strong>{passed ?? '—'}</strong>
    </div>
    <div className="verification-row">
    <span>
    <i className="dot amber-dot"/>Needs review</span>
    <strong>{failed ?? '—'}</strong>
    </div>
    <p className="metric-note">Only reports with recorded checks contribute to this rate.</p>
    <Link href="/report" className="panel-link">Explore verification results</Link>
    </Panel>
    <History reports={reports} error={error}/>
    <Panel title="On your radar" subtitle={watchStatus} action={<CalendarDays size={18} className="muted"/>}>
    <div className="schedule-list">
        {scheduled?.length === 0 && <p className="muted">No active topics yet.</p>}
        {scheduled?.slice(0, 2).map(t => <Link href="/watchlist" key={t.watchlist_id} className="schedule-row">
        <div className="schedule-date">
        <small>
        {new Date(t.next_run).toLocaleString(undefined, {month: 'short'}).toUpperCase()}
        </small>
        <strong>
        {new Date(t.next_run).getDate()}
        </strong>
        </div>
        <div>
        <strong>
        {t.topic}
        </strong>
        <small>
        {t.schedule_frequency} · {new Date(t.next_run).toLocaleTimeString(undefined, {timeStyle: 'short'})}</small>
        </div>
        </Link>)}
    </div>
    <Link href="/watchlist" className="panel-link">Open watchlist <ChevronRight size={16}/>
    </Link>
    </Panel>
    </div>
    <div className="active-banner">
    <div className="pulse-icon">
    <Radio size={21}/>
    </div>
    <div>
    <div className="inline-heading">
    <strong>Follow your research</strong></div><p>Return to the last run opened in this tab.</p>
    </div>
    <Link href="/progress" className="button">View live progress</Link>
    </div>
    <div className="bottom-note">
    <Sparkles size={15}/>
    <span>Better questions. Broader perspectives. Decisions grounded in evidence.</span>
    </div>
    </>;
}




