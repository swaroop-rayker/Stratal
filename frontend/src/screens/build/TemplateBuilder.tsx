// SCR-08 Architecture templates gallery (Frame A) and interactive builder (Frame B–D)
// (BUILD-2.1, BUILD-2.2, BUILD-2.3, SCR-08templates_v1.html).
import { useMemo, useState } from "react";
import { useLocation, useNavigate } from "react-router";

import {
  type ArchTemplateField,
  type ArchTemplateSummary,
  type Template,
  useArchTemplates,
  useBuildArchTemplate,
  useSaveTemplateV2,
  useTemplates,
} from "../../api/builder";
import { useDatasets, useVersion, useVersions } from "../../api/queries";
import { Modal } from "../../components/Modal";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon, Skeleton } from "../../components/ui";
import { bytes, count } from "../../lib/format";
import { type Graph, saveDraft } from "../../lib/graph";
import { type GraphV2, saveDraftV2 } from "../../lib/graph_v2";
import { langName } from "../../lib/languages";
import { TemplateDiagramView, TemplateListView } from "./TemplateDiagramView";

const CLASSIC_V1_TYPES = new Set(["labelled_images", "tabular", "labelled_text"]);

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
  savedDraft,
  onSelectVersion,
  onOpenFreeform,
  onOpenClassic,
}: {
  version: string | null;
  initialTemplate: string | null;
  initialPreset: string | null;
  savedDraft?: GraphV2 | null;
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
  const classicTemplates = useTemplates(null);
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

  // ---- Frame A: Architecture Eligibility Gate (SCREENS.md v13, SCR-08gate_v1.html)
  if (!templateId || !activeTemplate) {
    const dtype = versionInfo.data?.dtype ?? null;
    const langs = versionInfo.data?.languages ?? null;
    const splitCounts = (
      versionInfo.data?.counts as { split?: { splits?: Record<string, { rows?: number }> } } | undefined
    )?.split?.splits;
    const splitSummary = splitCounts
      ? (["train", "val", "test"] as const)
          .filter((k) => typeof splitCounts[k]?.rows === "number")
          .map((k) => `${count(splitCounts[k]?.rows ?? 0)} ${k}`)
          .join(" · ")
      : null;

    const eligibleTemplates = [...templates.data.filter((t) => t.compatible)].sort(
      (a, b) => Number(Boolean(b.recommended)) - Number(Boolean(a.recommended)),
    );
    const ineligibleTemplates = templates.data.filter((t) => !t.compatible);
    const classicEligible = dtype === null || CLASSIC_V1_TYPES.has(dtype);
    const classicRecommended = dtype === "tabular";
    const SIMPLE_NN_PRIORITY: Record<string, number> = {
      "Tabular MLP": 0,
      "Residual Tabular MLP": 1,
      MLP: 2,
      "Deep MLP": 3,
      "Small CNN": 4,
      "Residual CNN": 5,
      "Wide CNN": 6,
      "LSTM text classifier": 7,
      "GRU text classifier": 8,
      "Transformer text classifier": 9,
    };
    const simpleNnTemplates: Template[] = Array.isArray(classicTemplates.data)
      ? classicTemplates.data
          .filter(
            (t) =>
              t.builtin &&
              (dtype === null || t.dataset_type === dtype) &&
              (t.spec as { spec_version?: number } | null)?.spec_version !== 2,
          )
          .sort((a, b) => (SIMPLE_NN_PRIORITY[a.name] ?? 99) - (SIMPLE_NN_PRIORITY[b.name] ?? 99))
      : [];
    const eligibleTotal =
      eligibleTemplates.length +
      simpleNnTemplates.length +
      (classicEligible ? 1 : 0) +
      1; // + Free-form

    return (
      <div className="scr08">
        <div className="phead">
          <h1>Choose an architecture</h1>
          <span className="spacer" />
          <Button size="sm" onClick={() => { onOpenFreeform(); }}>
            Open free-form canvas
          </Button>
        </div>

        <div className="ds-strip" aria-label="Selected dataset split">
          {version && versionInfo.data ? (
            <>
              <strong>{versionInfo.data.dataset}</strong>
              <span className="mono">{version}</span>
              {dtype ? <Badge>{dtype}</Badge> : null}
              <span className="facts">
                {langs ? (
                  <>
                    <span>{langName(langs.source)} → {langName(langs.target)}</span>
                    {splitSummary ? <span className="sep" /> : null}
                  </>
                ) : null}
                {splitSummary ? <span className="mono">{splitSummary}</span> : null}
              </span>
              <span className="spacer" />
            </>
          ) : null}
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
        </div>

        <div className="gate-scroll">
          {!version ? (
            <div className="callout info">
              <Icon name="info" />
              <span>
                <strong>No dataset split chosen yet.</strong> Pick a split above to check which
                architectures can train on it, or open any template below in design mode.
              </span>
            </div>
          ) : null}

          {version && savedDraft ? (
            <div className="callout info" role="status">
              <Icon name="info" />
              <span>
                <strong>Saved draft found for this split:</strong>{" "}
                <span className="mono">{savedDraft.label || "untitled"}</span>.
              </span>
              <span className="spacer" />
              <Button size="sm" variant="primary" onClick={() => { onOpenFreeform(savedDraft); }}>
                Resume draft
              </Button>
            </div>
          ) : null}

          <div className="gate-sec-head">
            <h2>{version ? "Eligible for this split" : "Architecture templates"}</h2>
            <Badge>{`${String(eligibleTotal)} eligible`}</Badge>
            <span className="sub">
              {version
                ? "Recommended architecture first; all eligible designs can be customized and edited in free-form."
                : "Select a split to check training eligibility."}
            </span>
          </div>

          <div className="gate-grid" role="region" aria-label="Eligible architecture templates">
            {eligibleTemplates.map((t) => {
              const isRec = Boolean(t.recommended);
              return (
                <div key={t.id} className={`acard${isRec ? " rec" : ""}`}>
                  <div className="acard-top">
                    <span className="glyph" aria-hidden="true">{t.glyph}</span>
                    <h3>{t.name}</h3>
                    <span className="spacer" />
                    {isRec ? (
                      <Badge>★ Recommended</Badge>
                    ) : version ? (
                      <Badge>✓ Eligible</Badge>
                    ) : (
                      <Badge>{t.group}</Badge>
                    )}
                  </div>
                  <p className="blurb">{t.blurb}</p>
                  {isRec && t.recommended_reason ? (
                    <div className="fit-why">
                      <Icon name="check" />
                      <span>{t.recommended_reason}</span>
                    </div>
                  ) : null}
                  <div className="meta-row">
                    <span>{t.group}</span>
                    <span>·</span>
                    <span className="mono">
                      {compactCount(t.default_trainable)} trainable
                      {t.default_frozen > 0 ? ` · ${compactCount(t.default_frozen)} frozen` : ""}
                    </span>
                  </div>
                  <div className="acard-actions">
                    <Button
                      size="sm"
                      variant={isRec ? "primary" : undefined}
                      onClick={() => { openTemplate(t.id); }}
                    >
                      Customize &amp; build
                      <Icon name="chevron" />
                    </Button>
                  </div>
                </div>
              );
            })}

            {simpleNnTemplates.map((tpl) => {
              const isTabRec = classicRecommended && tpl.name === "Tabular MLP";
              const nodeCount = Array.isArray((tpl.spec as { nodes?: unknown[] } | null)?.nodes)
                ? (tpl.spec as { nodes: unknown[] }).nodes.length
                : 0;
              return (
                <div key={tpl.id} className={`acard${isTabRec ? " rec" : ""}`}>
                  <div className="acard-top">
                    <span className="glyph" aria-hidden="true">≡</span>
                    <h3>{tpl.name}</h3>
                    <span className="spacer" />
                    {isTabRec ? (
                      <Badge>★ Recommended</Badge>
                    ) : version ? (
                      <Badge>✓ Eligible</Badge>
                    ) : (
                      <Badge>Simple NN</Badge>
                    )}
                  </div>
                  <p className="blurb">{tpl.description}</p>
                  {isTabRec ? (
                    <div className="fit-why">
                      <Icon name="check" />
                      <span>
                        Dense MLP fits tabular features directly. (Tip: for trees, SVMs or boosting,
                        use Classical in the Train drawer.)
                      </span>
                    </div>
                  ) : null}
                  <div className="meta-row">
                    <span>Simple NN</span>
                    <span>·</span>
                    <span className="mono">{tpl.dataset_type}</span>
                    {nodeCount > 0 ? (
                      <>
                        <span>·</span>
                        <span className="mono">{String(nodeCount)} layers</span>
                      </>
                    ) : null}
                  </div>
                  <div className="acard-actions">
                    <Button
                      size="sm"
                      variant={isTabRec ? "primary" : undefined}
                      onClick={() => {
                        if (version) saveDraft(version, tpl.spec as unknown as Graph);
                        onOpenClassic();
                      }}
                    >
                      Open template
                      <Icon name="chevron" />
                    </Button>
                  </div>
                </div>
              );
            })}

            {classicEligible ? (
              <div className={`acard${classicRecommended && simpleNnTemplates.length === 0 ? " rec" : ""}`}>
                <div className="acard-top">
                  <span className="glyph" aria-hidden="true">≡</span>
                  <h3>Classic v1 (Blank / Saved)</h3>
                  <span className="spacer" />
                  {classicRecommended && simpleNnTemplates.length === 0 ? (
                    <Badge>★ Recommended</Badge>
                  ) : (
                    <Badge>✓ Eligible</Badge>
                  )}
                </div>
                <p className="blurb">
                  Start from an empty Classic v1 layer graph or load any template you saved.
                </p>
                {classicRecommended && simpleNnTemplates.length === 0 ? (
                  <div className="fit-why">
                    <Icon name="check" />
                    <span>
                      Dense MLP fits tabular features directly. (Tip: for trees, SVMs or boosting,
                      use Classical in the Train drawer.)
                    </span>
                  </div>
                ) : null}
                <div className="meta-row">
                  <span>Saved &amp; v1</span>
                </div>
                <div className="acard-actions">
                  <Button
                    size="sm"
                    variant={classicRecommended && simpleNnTemplates.length === 0 ? "primary" : undefined}
                    onClick={onOpenClassic}
                  >
                    Open Classic v1
                    <Icon name="chevron" />
                  </Button>
                </div>
              </div>
            ) : null}

            <div className="acard">
              <div className="acard-top">
                <span className="glyph" aria-hidden="true">❖</span>
                <h3>Free-form canvas</h3>
                <span className="spacer" />
                <Badge>✓ Eligible</Badge>
              </div>
              <p className="blurb">
                Start from any acyclic multi-input / multi-output graph using all 112 layers &amp;
                reusable blocks.
              </p>
              <div className="meta-row">
                <span>Custom</span>
                <span>·</span>
                <span className="mono">112 layers</span>
              </div>
              <div className="acard-actions">
                <Button size="sm" onClick={() => { onOpenFreeform(); }}>
                  Open free-form canvas
                  <Icon name="chevron" />
                </Button>
              </div>
            </div>
          </div>

          {ineligibleTemplates.length > 0 ? (
            <>
              <div className="gate-sec-head">
                <h2>Not eligible for this split</h2>
                <Badge tone="warn">{`⊘ ${String(ineligibleTemplates.length)} not eligible`}</Badge>
                <span className="sub">
                  Cannot train on this split — each card explains why. You can still open any
                  template in design-only mode.
                </span>
              </div>
              <div
                className="gate-grid"
                role="region"
                aria-label="Not eligible architecture templates"
              >
                {ineligibleTemplates.map((t) => (
                  <div key={t.id} className="acard inelig">
                    <div className="acard-top">
                      <span className="glyph" aria-hidden="true">{t.glyph}</span>
                      <h3>{t.name}</h3>
                      <span className="spacer" />
                      <Badge>⊘ Not eligible</Badge>
                    </div>
                    <p className="blurb">{t.blurb}</p>
                    <div className="fit-why">
                      <Icon name="info" />
                      <span>{t.incompatible_reason ?? "Does not match this dataset split."}</span>
                    </div>
                    <div className="meta-row">
                      <span>{t.group}</span>
                      <span>·</span>
                      <span className="mono">
                        {compactCount(t.default_trainable)} trainable
                        {t.default_frozen > 0 ? ` · ${compactCount(t.default_frozen)} frozen` : ""}
                      </span>
                    </div>
                    <div className="acard-actions">
                      <Button size="sm" disabled>
                        Cannot train on this split
                      </Button>
                      <span className="spacer" />
                      <Button size="sm" variant="ghost" onClick={() => { openTemplate(t.id); }}>
                        Design only →
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            </>
          ) : null}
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
    // Also mirror into SCR-09's draft slot so RunScreen loads this v2 spec directly.
    saveDraft(version, built.data.spec as unknown as Parameters<typeof saveDraft>[1]);
    void navigate(`/runs/new?version=${encodeURIComponent(version)}&kind=network`);
  }

  return (
    <div className="scr08">
      <div className="phead">
        <Button size="sm" variant="ghost" onClick={() => { setTemplateId(null); }}>
          <Icon name="back" />
          Architectures
        </Button>
        <h1>{activeTemplate.name}</h1>
        {activeTemplate.recommended ? <Badge>★ Recommended</Badge> : null}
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
