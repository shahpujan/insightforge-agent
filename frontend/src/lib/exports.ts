import { researchService } from './services';

export async function downloadMarkdown(runId: string) {
    const url = URL.createObjectURL(await researchService.markdown(runId));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'insightforge-' + runId + '.md';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function downloadPdf(runId: string) {
    const url = URL.createObjectURL(await researchService.pdf(runId));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'insightforge-' + runId + '.pdf';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}


