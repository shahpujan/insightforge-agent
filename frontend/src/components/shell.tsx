'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useState } from 'react';
import { LayoutDashboard, FileText, Radio, Eye, Plus, ChevronDown, CircleHelp, Menu, X, BriefcaseBusiness, FlaskConical } from 'lucide-react';
import { Logo } from './logo';
const navigation = [{ href: '/', label: 'Overview', icon: LayoutDashboard }, { href: '/brief', label: 'New brief', icon: Plus }, { href: '/progress', label: 'Research runs', icon: Radio }, { href: '/report', label: 'Reports & evidence', icon: FileText }, { href: '/watchlist', label: 'Watchlist', icon: Eye }];
export function Shell({ children }: {
    children: React.ReactNode;
}) {
    const pathname = usePathname();
    const [open, setOpen] = useState(false);
    const [help, setHelp] = useState(false);
    if (pathname === '/shared/report') return <>{children}</>;
    return <div className="app-shell">
    <a className="skip-link" href="#main">Skip to content</a>
    <aside className={`sidebar ${open ? 'mobile-open' : ''}`}>
    <Link href="/" className="brand" aria-label="InsightForge AI home — Discover · Connect · Understand">
    <Logo />
    </Link>
    <div className="workspace">
    <span className="workspace-icon"><BriefcaseBusiness size={16} aria-hidden /></span>
    <div>
    <strong>Research workspace</strong>
    </div>
    <ChevronDown size={15}/>
    </div>
    <div className="nav-label">WORKSPACE</div>
    <nav aria-label="Main navigation">
        {navigation.map(({ href, label, icon: Icon }) => <Link key={href} href={href} onClick={() => setOpen(false)} className={pathname === href ? 'nav-item active' : 'nav-item'} aria-current={pathname === href ? 'page' : undefined}>
        <Icon size={18}/>
        {label}
        </Link>)}
    </nav>
    <div className="sidebar-note">
    <span className="tiny-violet">MULTI-AGENT INTELLIGENCE</span>
    <h3>One brief.<br />Many perspectives.</h3>
    <p>Turn complex questions into evidence-backed decisions.</p>
    <Link href="/brief" className="small-link">Create a research brief <Plus size={14}/>
    </Link>
    </div>
    <div className="sidebar-bottom">
    <button className="nav-item" onClick={() => setHelp(!help)}>
    <CircleHelp size={18}/>Workspace guide</button>
    {help && <p className="help-copy">Start a brief, follow progress and open completed reports to inspect their sources.</p>}
    <div className="profile">
    <span className="avatar">AC</span>
    <div>
    <strong>Alex Chen</strong>
    <small>Strategy analyst · Demo</small>
    </div>
    </div>
    </div>
    </aside>
    <div className="app-content">
    <header className="topbar">
    <div className="breadcrumb">
    <button className="icon-button mobile-menu" aria-label={open ? 'Close menu' : 'Open menu'} onClick={() => setOpen(!open)}>
    {open ? <X size={20}/> : <Menu size={20}/>}
    </button>
    <span>Workspace</span>
    <span className="slash">/</span>
    <strong>
    {navigation.find(n => n.href === pathname)?.label || 'Research workspace'}
    </strong>
    </div>
    <div className="topbar-right">
    <span className="demo-indicator">
    <FlaskConical size={14}/> Demo profile · Not connected</span>
    <span className="top-divider"/>
    <span className="avatar small">AC</span>
    </div>
    </header>
    <main id="main" tabIndex={-1}>
    {children}
    </main>
    <footer><Link href="/watchlist">Watchlist and scheduling</Link><span>InsightForge AI · Research with perspective</span>
    </footer>
    </div>
    </div>;
}


