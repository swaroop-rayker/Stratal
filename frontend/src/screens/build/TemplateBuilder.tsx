// SCR-08 Architecture templates gallery (Frame A) and interactive builder (Frame B–D)
// (BUILD-2.1, BUILD-2.2, BUILD-2.3, SCR-08templates_v1.html).
import { useMemo, useState } from "react";
import { useLocation, useNavigate } from "react-router";

import {
  type ArchTemplateField,
  type ArchTemplateSummary,
  useArchTemplates,
  useBuildArchTemplate,
  useSaveTemplateV2,
} from "../../api/builder";
import { useDatasets, useVersion, useVersions } from "../../api/queries";
import { Modal } from "../../components/Modal";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon, Skeleton } from "../../components/ui";
import { bytes, count } from "../../lib/format";
import { type GraphV2, saveDraftV2 } from "../../lib/graph_v2";
import { TemplateDiagramView, TemplateListView } from "./TemplateDiagramView";

const GROUPS = ["Vision", "Language", "Generative", "Multimodal"] as const;

function compactCount(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} K`;
  return String(n);
}

function FieldInput({
  field,
  value,
  error,
  onChange,
}: {
  field: ArchTemplateField;
  value: unknown;
  error?: string;
  onChange: (next: unknown) => void;
}) {
  const id = `tpl-f-${field.key}`;
  const range =
    field.min !== null && field.min !== undefined && field.max !== null && field.max !== undefined
      ? `${String(field.min)}–${count(field.max)} · `
      : "";
  return (
    <div className={`field${error ? " error" : ""}`}>
      <label htmlFor={id}>
        <span className="mono">{field.key}</span>
        <span className="type">{field.type}</span>
      </label>
      {field.type === "enum" ? (
        <select
          id={id}
          className="select mono"
          value={typeof value === "string" || typeof value === "number" ? String(value) : ""}
          onChange={(e) => {
            const raw = e.target.value;
            const firstOpt = field.options?.[0];
            onChange(typeof firstOpt === "number" ? Number(raw) : raw);
          }}
        >
          {(field.options ?? []).map((opt) => (
            <option key={String(opt)} value={String(opt)}>
              {String(opt)}
            </option>
          ))}
        </select>
      ) : field.type === "bool" ? (
        <label className="ft-tog">
          <input
            id={id}
            type="checkbox"
            checked={Boolean(value)}
            onChange={(e) => { onChange(e.target.checked); }}
          />
          <span>{value ? "on" : "off"}</span>
        </label>
      ) : (
        <input
          id={id}
          className="input mono"
          type="number"
          value={typeof value === "number" ? value : Number(value ?? 0)}
          min={field.min ?? undefined}
          max={field.max ?? undefined}
          step={field.type === "float" ? 0.01 : 1}
          aria-invalid={error ? true : undefined}
          onChange={(e) => {
            const num = Number(e.target.value);
            if (!Number.isNaN(num)) onChange(num);
          }}
        />
      )}
      <small>{error ?? `${range}${field.help}`}</small>
    </div>
  );
}

export function TemplateBuilder({
  version,
  initialTemplate,
  initialPreset,
  onSelectVersion,
  onOpenFreeform,
  onOpenClassic,
}: {
  version: string | null;
  initialTemplate: string | null;
  initialPreset: string | null;
  onSelectVersion: (versionId: string) => void;
  onOpenFreeform: (spec?: GraphV2) => void;
  onOpenClassic: () => void;
}) {
  const navigate = useNavigate();
  const location = useLocation();
  const inspectState = (location.state as { inspectConfig?: Record<string, unknown> } | null)?.inspectConfig;
  const [templateId, setTemplateId] = useState<string | null>(initialTemplate);
  const [preset, setPreset] = useState<string | null>(initialPreset);
  const [overrides, setOverrides] = useState<Record<string, unknown>>(() => inspectState ?? {});
  const [selectedSection, setSelectedSection] = useState<string | null>(null);
  const [view, setView] = useState<"canvas" | "list">("canvas");
  const [saveOpen, setSaveOpen] = useState(false);
  const [saveName, setSaveName] = useState("");
  const [saveDesc, setSaveDesc] = useState("");

  const templates = useArchTemplates(version);
  const versionInfo = useVersion(version ?? "");
  const datasets = useDatasets();
  const [chosenDataset, setChosenDataset] = useState<string | null>(null);
  const datasetList = datasets.data?.items ?? [];
  const activeDataset = chosenDataset ?? versionInfo.data?.dataset ?? datasetList[0]?.slug ?? "";
  const versions = useVersions(activeDataset);
  const splits = useMemo(
    () => (versions.data?.items ?? []).filter((v) => v.stage === "split" || v.stage === "tokenize"),
    [versions.data],
  );

  const activeTemplate: ArchTemplateSummary | null = useMemo(
    () => templates.data?.find((t) => t.id === templateId) ?? null,
    [templates.data, templateId],
  );

  const built = useBuildArchTemplate(templateId, overrides, preset, version);
  const saveTemplate = useSaveTemplateV2();

  function openTemplate(id: string, nextPreset: string | null = null) {
    setTemplateId(id);
    setPreset(nextPreset);
    setOverrides({});
    const found = templates.data?.find((t) => t.id === id);
    const nonGlobal = found ? Object.keys(found.sections).find((k) => k !== "global") ?? null : null;
    setSelectedSection(nonGlobal);
  }

  function updateField(key: string, val: unknown) {
    setPreset(null);
    setOverrides((prev) => ({ ...(built.data?.config ?? {}), ...prev, [key]: val }));
  }

  const datasetBar = (
    <div className="dsbar">
      <select
        className="select"
        aria-label="Dataset"
        value={activeDataset}
        onChange={(e) => { setChosenDataset(e.target.value); }}
      >
        {datasetList.map((d) => (
          <option key={d.slug} value={d.slug}>
            {d.slug}
          </option>
        ))}
      </select>
      <select
        className="select"
        aria-label="Dataset split version"
        value={version ?? ""}
        onChange={(e) => { onSelectVersion(e.target.value); }}
      >
        <option value="">Choose a split…</option>
        {splits.map((v) => (
          <option key={v.version_id} value={v.version_id}>
            {v.dataset} · {v.version_id}
          </option>
        ))}
      </select>
      {versionInfo.data?.dtype ? (
        <span className="ends">{versionInfo.data.dtype}</span>
      ) : null}
      {templateId && built.data ? (
        built.data.compatible ? (
          <Badge>trains on this split</Badge>
        ) : (
          <Badge tone="warn">not this split</Badge>
        )
      ) : null}
    </div>
  );

  if (templates.isError) {
    return (
      <div className="scr08">
        <ErrorState
          error={templates.error}
          title="Architecture templates could not be loaded"
          onRetry={() => void templates.refetch()}
        />
      </div>
    );
  }

  if (templates.isLoading || !templates.data) {
    return (
      <div className="scr08">
        <Skeleton width={420} height={32} />
        <Skeleton width={960} height={420} />
      </div>
    );
  }

  // ---- Frame A: Gallery
  if (!templateId || !activeTemplate) {
    return (
      <div className="scr08">
        <div className="phead">
          <h1>Start from a template</h1>
          <span className="spacer" />
          <Button size="sm" onClick={() => { onOpenFreeform(); }}>
            Start empty
          </Button>
          <Button size="sm" variant="ghost" onClick={onOpenClassic}>
            Classic v1
          </Button>
        </div>
        {datasetBar}
        <div className="ft-gal" role="region" aria-label="Architecture templates gallery">
          {GROUPS.map((grp) => (
            <div key={grp} style={{ display: "contents" }}>
              <div className="pal-grp" style={{ gridColumn: "1 / -1" }}>
                {grp}
              </div>
              {templates.data
                .filter((t) => t.group === grp)
                .map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    className={`ft-card${t.compatible ? "" : " off"}`}
                    onClick={() => { openTemplate(t.id); }}
                  >
                    <span className="g" aria-hidden="true">
                      {t.glyph}
                    </span>
                    <b>{t.name}</b>
                    <span className="d">{t.blurb}</span>
                    <span className="m mono">
                      {compactCount(t.default_trainable)} trainable
                      {t.default_frozen > 0 ? ` · ${compactCount(t.default_frozen)} frozen` : ""}
                    </span>
                    {t.compatible ? (
                      <span className="ok">
                        <Icon name="check" />
                        Trains on this split
                      </span>
                    ) : (
                      <span className="why">
                        <Icon name="info" />
                        <span>{t.incompatible_reason}</span>
                      </span>
                    )}
                  </button>
                ))}
            </div>
          ))}
          <div className="pal-grp" style={{ gridColumn: "1 / -1" }}>
            Yours and the earlier ones
          </div>
          <button
            type="button"
            className="ft-card"
            style={{ gridColumn: "span 2" }}
            onClick={onOpenClassic}
          >
            <b>MLP · small CNN · residual CNN</b>
            <span className="d">
              The builder&apos;s first templates (BUILD-1.7) and every template you saved.
            </span>
          </button>
        </div>
      </div>
    );
  }

  // ---- Frame B–D: Interactive Template Builder
  const nonGlobalSecs = Object.keys(activeTemplate.sections).filter((k) => k !== "global");
  const curSection =
    selectedSection && nonGlobalSecs.includes(selectedSection)
      ? selectedSection
      : (nonGlobalSecs[0] ?? "global");
  const curConfig = built.data?.config ?? activeTemplate.defaults;
  const fieldProblems = built.data?.problems ?? [];
  const trainProblems = built.data?.report?.train_problems ?? [];
  const allProblems: { section?: string; field?: string; message: string }[] = [
    ...(built.data && !built.data.compatible && built.data.incompatible_reason
      ? [{ message: `${built.data.incompatible_reason} The design can be built and saved; training needs a matching split.` }]
      : []),
    ...fieldProblems.map((p) => ({ section: p.section, field: p.field, message: p.message })),
    ...trainProblems.map((p) => ({ field: p.field ?? undefined, message: p.message })),
  ];
  const badFieldMap = new Map(fieldProblems.map((p) => [p.field, p.message]));
  const badSecs = new Set(fieldProblems.map((p) => p.section));

  const trainable = built.data?.trainable_parameters ?? activeTemplate.default_trainable;
  const activeParams = built.data?.active_parameters ?? activeTemplate.default_active;
  const frozenParams = built.data?.frozen_parameters ?? activeTemplate.default_frozen;
  const fixedParams = built.data?.fixed_parameters ?? 0;
  const weightBytes = trainable * 4;
  const totalBytes = trainable * 16 + frozenParams * 2;
  const canContinue =
    version !== null &&
    built.data !== undefined &&
    built.data.spec !== null &&
    built.data.compatible &&
    allProblems.length === 0 &&
    built.data.report?.trainable === true;

  function continueToTraining() {
    if (!version || !built.data?.spec) return;
    saveDraftV2(version, built.data.spec);
    void navigate(`/runs/new?version=${encodeURIComponent(version)}&kind=network`);
  }

  return (
    <div className="scr08">
      <div className="phead">
        <Button size="sm" variant="ghost" onClick={() => { setTemplateId(null); }}>
          <Icon name="back" />
          Templates
        </Button>
        <h1>{activeTemplate.name}</h1>
        <span className="spacer" />
        <label className="ft-l">
          Template
          <select
            className="select"
            aria-label="Template"
            value={activeTemplate.id}
            onChange={(e) => { openTemplate(e.target.value); }}
          >
            {templates.data.map((t) => (
              <option key={t.id} value={t.id}>
                {t.group} · {t.name}
              </option>
            ))}
          </select>
        </label>
        <label className="ft-l">
          Start from
          <select
            className="select"
            aria-label="Start from preset"
            value={preset ?? ""}
            onChange={(e) => { openTemplate(activeTemplate.id, e.target.value || null); }}
          >
            <option value="">Stratal&apos;s default</option>
            {activeTemplate.presets.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </label>
        <span className="group-btns" role="group" aria-label="View">
          <Button size="sm" aria-pressed={view === "canvas"} onClick={() => { setView("canvas"); }}>
            <Icon name="branch" />
            Canvas
          </Button>
          <Button size="sm" aria-pressed={view === "list"} onClick={() => { setView("list"); }}>
            <Icon name="list" />
            List
          </Button>
        </span>
        <Button
          size="sm"
          disabled={!built.data?.spec}
          onClick={() => {
            if (built.data?.spec) onOpenFreeform(built.data.spec);
          }}
        >
          Open in free-form
        </Button>
        <Button size="sm" onClick={() => { openTemplate(activeTemplate.id); }}>
          Reset
        </Button>
        <Button
          size="sm"
          disabled={!built.data?.spec}
          onClick={() => {
            setSaveName(preset ?? activeTemplate.id);
            setSaveDesc(activeTemplate.blurb);
            setSaveOpen(true);
          }}
        >
          Save as template…
        </Button>
        <Button variant="primary" disabled={!canContinue} onClick={continueToTraining}>
          Continue to training
          <Icon name="chevron" />
        </Button>
      </div>

      {datasetBar}

      <div className="ft-build">
        <section className="panel" aria-label="Whole-model fields">
          <header>Template</header>
          <div className="ft-side">
            <div className="ft-blurb">
              <b>{activeTemplate.name}</b>
              <p>{activeTemplate.blurb}</p>
              <p>
                Trains on {activeTemplate.data_label}; {activeTemplate.objective}.
              </p>
            </div>
            <div className="pal-grp">{activeTemplate.sections.global ?? "Whole model"}</div>
            {activeTemplate.fields
              .filter((f) => f.section === "global")
              .map((f) => (
                <FieldInput
                  key={f.key}
                  field={f}
                  value={curConfig[f.key]}
                  error={badFieldMap.get(f.key)}
                  onChange={(v) => { updateField(f.key, v); }}
                />
              ))}
          </div>
        </section>

        <section className="panel" aria-label="Structure">
          <header>
            Structure
            <span className="spacer" />
            <span className="sub">
              {built.data?.diagram.cols.map((c) => c.title).join(" · ") ?? ""}
            </span>
          </header>
          {built.isError ? (
            <ErrorState
              error={built.error}
              title="Template could not be built"
              onRetry={() => void built.refetch()}
            />
          ) : !built.data ? (
            <div className="ft-side">
              <Skeleton width={520} height={340} />
            </div>
          ) : view === "canvas" ? (
            <TemplateDiagramView
              diagram={built.data.diagram}
              selectedSection={curSection}
              badSections={badSecs}
              onSelectSection={(sec) => {
                if (sec !== "global") setSelectedSection(sec);
              }}
            />
          ) : (
            <TemplateListView
              diagram={built.data.diagram}
              onSelectSection={(sec) => {
                if (sec !== "global") setSelectedSection(sec);
              }}
            />
          )}
        </section>

        <section className="panel" aria-label="Section inspector">
          <header>
            {activeTemplate.sections[curSection] ?? curSection}
            <span className="spacer" />
            <span className="sub">click a block to edit it</span>
          </header>
          <div className="ft-side">
            <div className="ft-secs" role="tablist" aria-label="Template sections">
              {nonGlobalSecs.map((sec) => (
                <button
                  key={sec}
                  type="button"
                  role="tab"
                  className="btn sm"
                  aria-selected={sec === curSection}
                  onClick={() => { setSelectedSection(sec); }}
                >
                  {activeTemplate.sections[sec] ?? sec}
                </button>
              ))}
            </div>
            {activeTemplate.fields
              .filter((f) => f.section === curSection)
              .map((f) => (
                <FieldInput
                  key={f.key}
                  field={f}
                  value={curConfig[f.key]}
                  error={badFieldMap.get(f.key)}
                  onChange={(v) => { updateField(f.key, v); }}
                />
              ))}
          </div>
        </section>
      </div>

      {allProblems.length > 0 ? (
        <div className="problems" role="region" aria-label="Problems">
          <header>
            <Icon name="alert" />
            {allProblems.length} {allProblems.length === 1 ? "problem" : "problems"}
          </header>
          {allProblems.map((p, i) => (
            <div key={i} className="prob">
              <Icon name="alert" />
              <span>
                {p.field ? (
                  <span className="mono">
                    {p.section ? `${activeTemplate.sections[p.section] ?? p.section} · ` : ""}
                    {p.field}{" "}
                  </span>
                ) : null}
                {p.message}
              </span>
            </div>
          ))}
        </div>
      ) : null}

      <div className="sumbar" role="status">
        <span>
          <span className="big">{count(trainable)}</span> trainable
        </span>
        {activeParams < trainable ? (
          <span className="key">active a token {compactCount(activeParams)}</span>
        ) : null}
        {frozenParams > 0 ? <span className="key">frozen {compactCount(frozenParams)}</span> : null}
        {fixedParams > 0 ? <span className="key">fixed {compactCount(fixedParams)}</span> : null}
        {(built.data?.diagram.parts ?? []).map(([name, val]) => (
          <span key={name} className="key">
            {name} {compactCount(val)}
          </span>
        ))}
        <span className="sep" />
        <span>AdamW</span>
        <span className="mem" aria-hidden="true">
          <i className="w" style={{ width: "25%" }} />
          <i className="g" style={{ width: "25%" }} />
          <i className="o" style={{ width: "50%" }} />
        </span>
        <span className="key w">weights {bytes(weightBytes)}</span>
        <span className="key g">gradients {bytes(weightBytes)}</span>
        <span className="key o">AdamW {bytes(weightBytes * 2)}</span>
        <span className="mono">= {bytes(totalBytes)}</span>
        <span className="spacer" />
        {allProblems.length > 0 ? (
          <span className="pill failed">
            <Icon name="alert" />
            {allProblems.length} {allProblems.length === 1 ? "problem" : "problems"}
          </span>
        ) : (
          <span className="pill completed">
            <Icon name="check" />
            No problems
          </span>
        )}
      </div>

      {built.data?.spec ? (
        <Modal
          open={saveOpen}
          onOpenChange={setSaveOpen}
          title="Save as template"
          footer={
            <>
              <Button onClick={() => { setSaveOpen(false); }}>Cancel</Button>
              <Button
                variant="primary"
                disabled={!saveName.trim() || saveTemplate.isPending}
                onClick={() => {
                  const specToSave = built.data.spec;
                  if (!specToSave) return;
                  saveTemplate.mutate(
                    {
                      name: saveName.trim(),
                      description: saveDesc.trim(),
                      dataset_type: versionInfo.data?.dtype ?? "labelled_images",
                      spec: specToSave,
                    },
                    { onSuccess: () => { setSaveOpen(false); } },
                  );
                }}
              >
                Save template
              </Button>
            </>
          }
        >
          <div className="field">
            <label htmlFor="tpl-save-name">Name</label>
            <input
              id="tpl-save-name"
              className="input"
              value={saveName}
              onChange={(e) => { setSaveName(e.target.value); }}
            />
          </div>
          <div className="field">
            <label htmlFor="tpl-save-desc">Description</label>
            <input
              id="tpl-save-desc"
              className="input"
              value={saveDesc}
              onChange={(e) => { setSaveDesc(e.target.value); }}
            />
          </div>
        </Modal>
      ) : null}
    </div>
  );
}
