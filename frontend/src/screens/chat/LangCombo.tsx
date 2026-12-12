// SCR-12's From and To menus (SCREENS.md v10; SCR-12translate_v2, G2 approved 2026-12-12):
// a button that opens a listbox above it. With Better, a search field at the top filters the
// 202 languages by name or code (matched letters underlined, not coloured only), and the list
// scrolls inside the menu. With Fast, six entries and no search. Arrow keys move, Enter
// chooses, Esc closes and gives focus back to the button.
import { type KeyboardEvent, type ReactNode, useEffect, useId, useMemo, useRef, useState } from "react";

import { Button, Icon } from "../../components/ui";

export interface ComboItem {
  /** ``null`` for "follow the detection" (From's Detected entry). */
  code: string | null;
  label: string;
  /** Right-aligned, muted: the code, or how the language was found. */
  aside?: string;
  /** The tooltip: the model and its score with Fast. */
  title?: string;
}

export interface ComboGroup {
  heading: string;
  items: ComboItem[];
  /** Searched by the filter; the others (Detected, Measured here) hide while filtering. */
  searchable?: boolean;
}

function matches(item: ComboItem, q: string): 0 | 1 | null {
  const name = item.label.toLowerCase();
  if (name.startsWith(q) || (item.code ?? "").toLowerCase().startsWith(q)) return 0;
  return name.includes(q) ? 1 : null;
}

function Marked({ text, q }: { text: string; q: string }) {
  const at = q ? text.toLowerCase().indexOf(q) : -1;
  if (at < 0) return <>{text}</>;
  return (
    <>
      {text.slice(0, at)}
      <mark>{text.slice(at, at + q.length)}</mark>
      {text.slice(at + q.length)}
    </>
  );
}

export function LangCombo({ label, value, display, groups, searchable, searchHint, onPick, footer }: {
  /** "From" or "To": names the button and the list. */
  label: string;
  value: string | null;
  display: ReactNode;
  groups: ComboGroup[];
  searchable: boolean;
  searchHint?: string;
  onPick: (code: string | null) => void;
  /** Under the list: the failed-to-load note. */
  footer?: ReactNode;
}) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const [active, setActive] = useState(0);
  const root = useRef<HTMLSpanElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const query = q.trim().toLowerCase();

  // The groups as shown: while filtering, only the searchable ones, names that start with the
  // text first, then names that contain it.
  const shown = useMemo(() => {
    if (!query) return groups.filter((g) => g.items.length);
    return groups
      .filter((g) => g.searchable)
      .map((g) => {
        const hits = g.items.map((item) => ({ item, rank: matches(item, query) })).filter((h) => h.rank !== null);
        return { ...g, heading: `${g.heading} · ${String(hits.length)}`, items: [...hits.filter((h) => h.rank === 0), ...hits.filter((h) => h.rank === 1)].map((h) => h.item) };
      })
      .filter((g) => g.items.length);
  }, [groups, query]);
  const flat = shown.flatMap((g) => g.items);

  useEffect(() => {
    if (!open) return;
    const close = (event: MouseEvent) => {
      if (root.current && !root.current.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => { document.removeEventListener("mousedown", close); };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    list.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
  }, [open, active]);

  const show = () => {
    const at = flat.findIndex((item) => item.code === value);
    setQ("");
    setActive(Math.max(0, at));
    setOpen(true);
  };
  const choose = (item: ComboItem | undefined) => {
    if (!item) return;
    onPick(item.code);
    setOpen(false);
    button.current?.focus();
  };
  const onKey = (event: KeyboardEvent) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      setActive((n) => Math.min(flat.length - 1, Math.max(0, n + step)));
    } else if (event.key === "Home" || event.key === "End") {
      event.preventDefault();
      setActive(event.key === "Home" ? 0 : flat.length - 1);
    } else if (event.key === "Enter") {
      event.preventDefault();
      choose(flat[active]);
    } else if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      setOpen(false);
      button.current?.focus();
    }
  };
  const optionId = (n: number) => `${id}-o${String(n)}`;
  let n = -1;

  return (
    <span className="tr-combo-root" ref={root}>
      <button
        ref={button}
        type="button"
        className="tr-sel"
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => { if (open) setOpen(false); else show(); }}
        onKeyDown={(e) => { if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); show(); } }}
      >
        <span className="sr-only">{label}: </span>
        {display}
        <Icon name="down" />
      </button>
      {open ? (
        <div className="tr-menu tr-combo" onKeyDown={onKey}>
          {searchable ? (
            <span className="srch">
              <Icon name="search" />
              <input
                // The person opened the menu to choose: the search field takes the keys at once.
                autoFocus
                role="combobox"
                aria-label={`Search ${label} languages`}
                aria-expanded
                aria-controls={`${id}-list`}
                aria-activedescendant={flat.length ? optionId(active) : undefined}
                aria-autocomplete="list"
                placeholder={searchHint}
                value={q}
                onChange={(e) => { setQ(e.target.value); setActive(0); }}
              />
            </span>
          ) : null}
          <div
            ref={list}
            id={`${id}-list`}
            role="listbox"
            aria-label={label}
            className="tr-list"
            // Without a search field the list itself takes the keys.
            autoFocus={!searchable}
            tabIndex={searchable ? -1 : 0}
            aria-activedescendant={!searchable && flat.length ? optionId(active) : undefined}
          >
            {shown.length === 0 ? (
              <div className="none" role="status">
                <b>No language matches &ldquo;{q.trim()}&rdquo;.</b>
                <span>Search by English name or code, e.g. &ldquo;Marathi&rdquo; or &ldquo;mr&rdquo;.</span>
              </div>
            ) : (
              shown.map((group) => (
                <div key={group.heading} role="group" aria-label={group.heading}>
                  <div className="hd" aria-hidden="true">{group.heading}</div>
                  {group.items.map((item) => {
                    n += 1;
                    const at = n;
                    return (
                      <div
                        key={`${group.heading}-${item.code ?? "detected"}`}
                        id={optionId(at)}
                        role="option"
                        aria-selected={at === active}
                        className={at === active ? "opt is-active" : "opt"}
                        title={item.title}
                        onMouseEnter={() => { setActive(at); }}
                        onMouseDown={(e) => { e.preventDefault(); }}
                        onClick={() => { choose(item); }}
                      >
                        <span className="nm"><Marked text={item.label} q={query} /></span>
                        {item.code !== null && item.code === value ? <Icon name="check" /> : null}
                        {item.aside ? <code>{item.aside}</code> : null}
                      </div>
                    );
                  })}
                </div>
              ))
            )}
          </div>
          {footer}
        </div>
      ) : null}
    </span>
  );
}

/** The note under a list that could not load (SCREENS.md v10's state). */
export function ListFailed({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="none" role="alert">
      <b>Languages could not be loaded.</b>
      <span>Only Fast&apos;s languages for now.</span>
      <Button size="sm" variant="ghost" onClick={onRetry}>
        <Icon name="refresh" />
        Try again
      </Button>
    </div>
  );
}
