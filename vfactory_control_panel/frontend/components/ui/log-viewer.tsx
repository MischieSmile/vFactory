"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { ArrowDown, Pause, Play, Copy, Check } from "lucide-react";

interface LogViewerProps {
  jobId: number;
  jobStatus: string;
  className?: string;
}

export function LogViewer({ jobId, jobStatus, className }: LogViewerProps) {
  const [logs, setLogs] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [autoScroll, setAutoScroll] = useState(true);
  const [paused, setPaused] = useState(false);
  const [copied, setCopied] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const isRunning = jobStatus === "running" || jobStatus === "queued";

  const fetchLogs = useCallback(async () => {
    try {
      const { logs: text } = await api.jobs.logs(jobId);
      setLogs(text ?? "");
    } catch {
      // ignore fetch errors during polling
    } finally {
      setLoading(false);
    }
  }, [jobId]);

  useEffect(() => {
    setLoading(true);
    setLogs("");
    fetchLogs();
  }, [fetchLogs]);

  useEffect(() => {
    if (!isRunning || paused) return;
    const iv = setInterval(fetchLogs, 2000);
    return () => clearInterval(iv);
  }, [isRunning, paused, fetchLogs]);

  useEffect(() => {
    if (autoScroll && containerRef.current) {
      containerRef.current.scrollTop = containerRef.current.scrollHeight;
    }
  }, [logs, autoScroll]);

  function handleScroll() {
    if (!containerRef.current) return;
    const { scrollTop, scrollHeight, clientHeight } = containerRef.current;
    const atBottom = scrollHeight - scrollTop - clientHeight < 40;
    setAutoScroll(atBottom);
  }

  function scrollToBottom() {
    if (containerRef.current) {
      containerRef.current.scrollTop = containerRef.current.scrollHeight;
      setAutoScroll(true);
    }
  }

  async function handleCopy() {
    if (!logs) return;
    try {
      await navigator.clipboard.writeText(logs);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // clipboard API may not be available
    }
  }

  return (
    <div className={cn("relative", className)}>
      {/* Toolbar */}
      <div className="absolute right-2 top-2 z-10 flex items-center gap-1">
        {logs && (
          <button
            onClick={handleCopy}
            className="flex items-center gap-1 rounded-md bg-zinc-800/90 px-2 py-1 text-[10px] text-zinc-400 hover:text-zinc-200 transition-colors border border-zinc-700/50"
            title="Copy logs to clipboard"
          >
            {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
            {copied ? "Copied" : "Copy"}
          </button>
        )}
        {isRunning && (
          <button
            onClick={() => setPaused((p) => !p)}
            className="flex items-center gap-1 rounded-md bg-zinc-800/90 px-2 py-1 text-[10px] text-zinc-400 hover:text-zinc-200 transition-colors border border-zinc-700/50"
            title={paused ? "Resume auto-refresh" : "Pause auto-refresh"}
          >
            {paused ? <Play className="h-3 w-3" /> : <Pause className="h-3 w-3" />}
            {paused ? "Resume" : "Live"}
          </button>
        )}
      </div>

      {/* Log content */}
      <div
        ref={containerRef}
        onScroll={handleScroll}
        className="log-viewer max-h-[500px] overflow-auto rounded-lg border border-border bg-black/50 p-4 text-zinc-300"
      >
        {loading ? (
          <span className="text-muted-foreground animate-pulse">Loading logs...</span>
        ) : logs ? (
          <>
            {logs}
            {isRunning && !paused && (
              <span className="inline-block ml-1 animate-pulse text-primary">|</span>
            )}
          </>
        ) : (
          <span className="text-muted-foreground/50">No logs yet.</span>
        )}
      </div>

      {/* Scroll to bottom */}
      {!autoScroll && (
        <button
          onClick={scrollToBottom}
          className="absolute bottom-3 right-3 flex items-center gap-1 rounded-full bg-primary/90 px-2.5 py-1 text-[10px] font-medium text-white shadow-lg hover:bg-primary transition-colors"
        >
          <ArrowDown className="h-3 w-3" />
          Bottom
        </button>
      )}
    </div>
  );
}
