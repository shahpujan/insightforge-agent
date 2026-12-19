'use client';

import { useEffect, useState } from 'react';
import { Logo } from '@/components/logo';
import { Badge } from '@/components/ui';
import { ReportMarkdown, reportSections } from '@/components/report-markdown';
import { researchService, type SharedReport } from '@/lib/services';

export default function SharedReportPage() {
    const [report, setReport] = useState<SharedReport>();
    const [error, setError] = useState('');

    useEffect(() => {
        let controller: AbortController;
        function load() {
            controller?.abort();
            controller = new AbortController();
            const { signal } = controller;
            setReport(undefined);
            setError('');
            researchService.sharedReport(window.location.hash, signal).then(data => {
                if (!signal.aborted) setReport(data);
            }).catch(err => {
                if (!signal.aborted) setError(err.message);
            });
        }
        load();
        window.addEventListener('hashchange', load);
        return () => {
            controller.abort();
            window.removeEventListener('hashchange', load);
        };
    }, []);

    return <main style={{ maxWidth: 1040 }}>
        <div className="report-toolbar"><Logo/><Badge>Read only</Badge></div>
        {error ? <p className="error-message" role="alert">{error}</p>
            : !report ? <p role="status">Loading shared report…</p>
            : <article className="report-document" style={{ overflowWrap: 'anywhere' }}>
                <div className="report-cover">
                    <Badge tone="violet">RESEARCH BRIEF</Badge>
                    <h1>{report.research_brief}</h1>
                </div>
                <ReportMarkdown sections={reportSections(report.markdown_report)}/>
            </article>}
    </main>;
}
