'use client';
import { useEffect, useState } from 'react';
import Link from 'next/link';
import { FileText, ChevronRight } from 'lucide-react';
import { Badge, Panel } from './ui';
import type { ReportSummary } from '@/lib/types';

export function useData<T>(load: (signal: AbortSignal) => Promise<T>) {
    const [data, setData] = useState<T>();
    const [error, setError] = useState('');
    useEffect(() => {
        const controller = new AbortController();
        load(controller.signal).then(value => {
            if (!controller.signal.aborted) setData(value);
        }).catch(err => {
            if (!controller.signal.aborted) setError(err.message);
        });
        return () => controller.abort();
    }, [load]);
    return { data, error };
}

export function History({ reports, error }: { reports?: ReportSummary[]; error: string }) {
    return <Panel className="recent-reports-panel" title="Research reports" subtitle="Completed research and saved evidence">
        {error ? <p role="alert" className="error-message">Could not load reports. {error}</p>
        : !reports ? <p role="status">Loading reports…</p>
        : !reports.length ? <div className="empty-state">No reports yet. <Link href="/brief" className="text-link">New brief</Link></div>
        : <div className="report-list">{reports.map((r, i) => {
            const rate = r.verification_summary?.pass_rate;
            return <Link href={'/report?run_id=' + encodeURIComponent(r.run_id)} className="report-row" key={r.run_id}>
                <span className={'report-icon tint-' + i % 3}><FileText size={21}/></span>
                <div className="report-info"><strong>{r.research_brief}</strong><small>{r.run_id}</small></div>
                <Badge>{rate == null ? 'No checks' : rate + '% passed'}</Badge><ChevronRight size={18}/>
            </Link>;
        })}</div>}
    </Panel>;
}
