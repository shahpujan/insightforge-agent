export type SourceType = 'Web' | 'PDF' | 'Database' | 'Entity graph';
export type TaskStatus = 'Queued' | 'Running' | 'Done' | 'Failed';
export interface Evidence {
    id: string;
    type: SourceType;
    title: string;
    date: string;
    credibility: number;
    passage: string;
    locator: string;
}
export interface WatchTopic {
    id: string;
    title: string;
    cadence: string;
    paused: boolean;
    lastRun: string;
    nextRun: string;
}

export interface Uploaded {
    document_id: string; filename: string; status: 'indexed' | 'failed' | 'rejected';
    chunk_count: number; error?: string;
}
export interface ResearchStatus {
    error_message?: string;
    run_id: string; research_brief: string; status: string;
    needs_clarification: boolean; clarification_question: string | null;
    created_at: string; updated_at: string;
    tasks: { task_id: string; query: string; source_type: string; priority: number; time_horizon: string; status: string }[];
}
export interface SourceInfo {
    source_type: string; metadata: Record<string, unknown>;
}
export interface Source extends SourceInfo {
    source_id: string; content: unknown;
}
interface Claim { statement: string; evidence_ids: string[] }
interface Check extends Claim {
    claim_id: string; source_ids: string[]; status: string; reason?: string; similarity_score?: number;
}
export interface ReportSummary {
    run_id: string; research_brief: string;
    verification_summary?: { total_checked?: number; passed?: number; failed?: number; pass_rate?: number; unverified_claims?: Check[] };
}
export interface Report extends ReportSummary {
    markdown_report: string; source_ids: string[];
    research_results?: { task_id: string; success: boolean }[];
    synthesis_metadata?: { failed_sources?: unknown[] };
    fact_checker_output?: { verification_results?: Check[] };
    writer_output?: {
        structured_report?: { executive_summary: Claim[]; sections: { claims: Claim[] }[] };
        evidence_lookup?: Record<string, {
            primary_source_id: string; supporting_source_ids?: string[]; conflicting_source_ids?: string[];
            source_evidence?: {source_id: string}[];
            source_provenance?: Record<string, SourceInfo>;
        }>;
    };
}


