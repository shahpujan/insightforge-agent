'use client';
import { useEffect, useRef } from 'react';
import { X } from 'lucide-react';
export function Badge({ children, tone = 'neutral' }: {
    children: React.ReactNode;
    tone?: string;
}) {
    return <span className={`badge ${tone}`}>
    {children}
    </span>;
}
export function PageHeading({ eyebrow, title, description, action }: {
    eyebrow: string;
    title: string;
    description: string;
    action?: React.ReactNode;
}) {
    return <div className="page-heading">
    <div>
    <div className="eyebrow">
    {eyebrow}
    </div>
    <h1>
    {title}
    </h1>
    <p>
    {description}
    </p>
    </div>
    {action}
    </div>;
}
export function Panel({ title, subtitle, action, children, className = '' }: {
    title: string;
    subtitle?: string;
    action?: React.ReactNode;
    children: React.ReactNode;
    className?: string;
}) {
    return <section className={`panel ${className}`}>
    <div className="panel-heading">
    <div>
    <h2>
    {title}
    </h2>
        {subtitle && <p>
        {subtitle}
        </p>}
    </div>
    {action}
    </div>
    {children}
    </section>;
}
export function Modal({ title, children, onClose, drawer = false }: {
    title: string;
    children: React.ReactNode;
    onClose: () => void;
    drawer?: boolean;
}) {
    const ref = useRef<HTMLDialogElement>(null);
    useEffect(() => { const dialog = ref.current; dialog?.showModal(); return () => dialog?.close(); }, []);
    return <dialog ref={ref} className={drawer ? 'modal drawer' : 'modal'} onCancel={onClose}>
    <div className="panel-heading">
    <h2>
    {title}
    </h2>
    <button className="icon-button" aria-label="Close dialog" onClick={onClose}>
    <X size={20}/>
    </button>
    </div>
    {children}
    </dialog>;
}
