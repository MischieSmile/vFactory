"use client";

import { Dialog, DialogBody, DialogFooter } from "./dialog";
import { Button } from "./button";
import { AlertTriangle } from "lucide-react";

interface ConfirmDialogProps {
  open: boolean;
  onClose: () => void;
  onConfirm: () => void;
  title: string;
  description?: string;
  confirmText?: string;
  cancelText?: string;
  variant?: "destructive" | "warning" | "default";
  loading?: boolean;
}

export function ConfirmDialog({
  open,
  onClose,
  onConfirm,
  title,
  description,
  confirmText = "Confirm",
  cancelText = "Cancel",
  variant = "default",
  loading = false,
}: ConfirmDialogProps) {
  return (
    <Dialog open={open} onClose={onClose} size="sm">
      <DialogBody>
        <div className="flex gap-4">
          {variant !== "default" && (
            <div
              className={
                variant === "destructive"
                  ? "flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-destructive/10"
                  : "flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-warning/10"
              }
            >
              <AlertTriangle
                className={
                  variant === "destructive"
                    ? "h-5 w-5 text-destructive"
                    : "h-5 w-5 text-warning"
                }
              />
            </div>
          )}
          <div>
            <h3 className="text-sm font-semibold text-foreground">{title}</h3>
            {description && (
              <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">{description}</p>
            )}
          </div>
        </div>
      </DialogBody>
      <DialogFooter>
        <Button variant="ghost" size="sm" onClick={onClose} disabled={loading}>
          {cancelText}
        </Button>
        <Button
          variant={variant === "destructive" ? "destructive" : "default"}
          size="sm"
          onClick={onConfirm}
          loading={loading}
        >
          {confirmText}
        </Button>
      </DialogFooter>
    </Dialog>
  );
}
