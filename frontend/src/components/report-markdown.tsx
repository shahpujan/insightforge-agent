import type { ReactNode } from 'react';
import { Badge } from './ui';
import { cleanText } from '@/lib/source-display';

export function reportSections(markdown: string) {
    return markdown.split(/^#{1,6} +/m).filter(s => s.trim()).map(s => {
        const [title, ...lines] = s.trim().split(/\r?\n/);
        return { title, lines: lines.filter(line => line.trim()) };
    });
}

// Render the Writer's Markdown subset as React text. Shared citations stay plain text.
export function ReportMarkdown({ sections, renderText = cleanText, citations }: {
    sections: ReturnType<typeof reportSections>;
    renderText?: (text: string) => ReactNode;
    citations?: (line: string) => ReactNode;
}) {
    function inline(text: string) {
        return text.split(/(\*\*[^*]+\*\*|\[UNVERIFIED\])/g).map((part, i) =>
            part === '[UNVERIFIED]' ? <span className="unverified" key={i}>{part}</span>
            : part.startsWith('**') && part.endsWith('**') ? <strong key={i}>{renderText(part.slice(2,-2))}</strong> : renderText(part));
    }
    if (!sections.length) return <p>No report text available.</p>;
    return sections.map(({title, lines}, i) => <section key={i} id={'section-' + i} className="report-section">
        <h2>{inline(title)}</h2>
        {lines.map((line, j) => {
            const confidence = line.match(/^\*\*Confidence: (HIGH|MEDIUM|LOW)\*\*$/i)?.[1];
            if (confidence) return <Badge key={j} tone={confidence === 'HIGH' ? 'green' : confidence === 'LOW' ? 'red' : 'amber'}>{confidence} CONFIDENCE</Badge>;
            if (line.startsWith('- ')) return <ul key={j}><li>{inline(line.slice(2))}</li></ul>;
            return <p key={j} className="serif">{inline(line)} {citations?.(line)}</p>;
        })}
    </section>);
}
