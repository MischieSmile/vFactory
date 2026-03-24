"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { cn } from "@/lib/utils";
import {
  LayoutDashboard,
  Users,
  Search,
  Layers,
  Database,
  ListOrdered,
  ClipboardCheck,
  Terminal,
  HardDrive,
  Wrench,
  Menu,
  X,
} from "lucide-react";

const NAV_SECTIONS = [
  {
    label: null,
    items: [
      { href: "/", label: "Dashboard", icon: LayoutDashboard },
      { href: "/characters", label: "Characters", icon: Users },
    ],
  },
  {
    label: "Pipeline",
    items: [
      { href: "/stage1", label: "Stage 1 \u2014 Discovery", icon: Search },
      { href: "/stage2", label: "Stage 2 \u2014 Identity", icon: Layers },
      { href: "/stage3", label: "Stage 3 \u2014 Expansion", icon: Database },
    ],
  },
  {
    label: "Operations",
    items: [
      { href: "/jobs", label: "Jobs", icon: ListOrdered },
      { href: "/review", label: "Review", icon: ClipboardCheck },
      { href: "/operations", label: "Bootstrap", icon: Wrench },
    ],
  },
  {
    label: "System",
    items: [
      { href: "/runtime", label: "Runtime", icon: Terminal },
      { href: "/models", label: "Models", icon: HardDrive },
    ],
  },
];

function SidebarContent({ onNavigate }: { onNavigate?: () => void }) {
  const pathname = usePathname();

  return (
    <>
      <div className="border-b border-border px-5 py-4">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-md bg-primary/15">
            <span className="text-xs font-bold text-primary">vF</span>
          </div>
          <div>
            <p className="text-xs font-semibold text-foreground leading-tight">vFactory</p>
            <p className="text-[10px] text-muted-foreground leading-tight">Control Panel</p>
          </div>
        </div>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 py-3 space-y-5">
        {NAV_SECTIONS.map((section, si) => (
          <div key={si}>
            {section.label && (
              <p className="mb-1.5 px-3 text-[10px] font-semibold uppercase tracking-widest text-muted-foreground/60">
                {section.label}
              </p>
            )}
            <div className="space-y-0.5">
              {section.items.map(({ href, label, icon: Icon }) => {
                const active = pathname === href || (href !== "/" && pathname.startsWith(href));
                return (
                  <Link
                    key={href}
                    href={href}
                    onClick={onNavigate}
                    className={cn(
                      "flex items-center gap-2.5 rounded-md px-3 py-2 text-[13px] transition-colors",
                      active
                        ? "bg-primary/12 text-primary font-medium"
                        : "text-muted-foreground hover:bg-accent hover:text-foreground"
                    )}
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    {label}
                  </Link>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      <div className="border-t border-border px-5 py-3">
        <p className="text-[10px] text-muted-foreground/50">v0.1.0</p>
      </div>
    </>
  );
}

export function Sidebar() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const pathname = usePathname();

  // Close mobile sidebar on route change
  useEffect(() => {
    setMobileOpen(false);
  }, [pathname]);

  return (
    <>
      {/* Mobile hamburger button */}
      <button
        onClick={() => setMobileOpen(true)}
        className="fixed left-3 top-3 z-40 flex h-9 w-9 items-center justify-center rounded-lg border border-border bg-card shadow-lg lg:hidden"
        aria-label="Open navigation"
      >
        <Menu className="h-4 w-4 text-foreground" />
      </button>

      {/* Mobile overlay */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm lg:hidden animate-fade-in"
          onClick={() => setMobileOpen(false)}
        >
          <aside
            className="flex h-full w-64 flex-col border-r border-border bg-card shadow-2xl animate-slide-in-left"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="absolute right-2 top-3">
              <button
                onClick={() => setMobileOpen(false)}
                className="rounded-md p-1 text-muted-foreground hover:text-foreground"
                aria-label="Close navigation"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <SidebarContent onNavigate={() => setMobileOpen(false)} />
          </aside>
        </div>
      )}

      {/* Desktop sidebar */}
      <aside className="hidden lg:flex h-screen w-56 flex-col border-r border-border bg-card shrink-0">
        <SidebarContent />
      </aside>
    </>
  );
}
