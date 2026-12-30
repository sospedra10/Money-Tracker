export type Meta = {
  categories: string[];
  investment_categories: string[];
  non_investment_categories: string[];
  risk_liquidity_profile: Record<
    string,
    { risk: number; liquidity: number; expected_return: number }
  >;
  volatility_assumptions: Record<string, number>;
};

export type ProjectionSettings = {
  years: number;
  lookback_months: number;
  rates: Record<string, number>;
  /** Only the categories where the user replaced the automatic contribution. */
  contributions: Record<string, number>;
};

export type DashboardRequest = {
  interest_rates?: Record<string, number> | null;
  contributions?: Record<string, number>;
  lookback_months?: number;
  projection_years?: number;
};

export type SnapshotRow = Record<string, string | number>;

export type HomeChange = { date: string; kind: "valuation" | "extra" | "balance"; amount: number };
export type Home = {
  name: string; bank: string; ownership: number;
  signed: string; purchase: number; appraisal: number; principal: number; rate: number;
  months: number; payment: number; adjustment: number; postage: number; fein_total: number;
  itp: number; closing: number; renovations: number; ibi: number; community: number;
  insurance: number; maintenance: number; rent: number; growth: number; changes: HomeChange[];
};
export type PropertyReport = {
  id: string; valued: string; estimate: number;
  home: Home; revision: number; today: string; confirmed: string | null;
  value: number; debt: number;
  payments: {date: string; principal: number; interest: number; total: number; debt: number}[];
  points: {date: string; value: number; debt: number}[];
};
export function createProperty(home: Home) {
  return apiFetch<PropertyReport>("/api/v1/properties", { method: "POST", body: JSON.stringify({ home }) });
}
export function saveProperty(id: string, home: Home, revision: number) {
  return apiFetch<PropertyReport>(`/api/v1/properties/${id}`, {
    method: "PUT", body: JSON.stringify({ home, revision }),
  });
}
export function deleteProperty(id: string) {
  return apiFetch<void>(`/api/v1/properties/${id}`, { method: "DELETE" });
}
export function restoreProperty(id: string) {
  return apiFetch<void>(`/api/v1/properties/${id}/restore`, { method: "POST" });
}

export function fetchProjectionSettings() {
  return apiFetch<ProjectionSettings | null>("/api/v1/settings/projection");
}
export function saveProjectionSettings(settings: ProjectionSettings) {
  return apiFetch<ProjectionSettings>("/api/v1/settings/projection", {
    method: "PUT", body: JSON.stringify(settings),
  });
}

export type DashboardResponse = {
  properties: PropertyReport[];
  has_data: boolean;
  message?: string;
  latest?: {
    as_of: string;
    gross: number;
    debt: number;
    balances: Record<string, number>;
    total: number;
  };
  snapshots?: {
    series: SnapshotRow[];
  };
  monthly?: {
    changes_long: Array<{ month: string; category: string; change: number }>;
    inferred_contributions: {
      lookback_months: number;
      total: number;
      by_category: Record<string, number>;
      series: Array<Record<string, string | number>>;
    };
  };
  kpis?: {
    liquidity_total: number;
    annual_passive_income: number;
    inferred_monthly_contribution_total: number;
  };
  allocation?: Record<string, number>;
  projection?: {
    years: number;
    lookback_months: number;
    deterministic: Array<{ date: string; value: number }>;
    summary: Array<{ label: string; years: number; total: number }>;
    warnings: {
      unapplied_outflows: Array<{ category: string; monthly: number }>;
      unseen_mortgage: number;
    };
    category_breakdown: Array<{
      category: string;
      current_balance: number;
      annual_return: number;
      inferred_monthly_contribution: number;
      manual_contribution: number | null;
      projected_balance: number;
    }>;
  };
};

export type HistoryEntry = {
  id: string;
  category: string;
  amount: number;
  date: string;
};

export type HistoryEntryPayload = {
  category: string;
  amount: number;
  date?: string;
};

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  }).catch(() => {
    throw new Error("No se puede conectar con el servidor. Comprueba que Money Tracker sigue abierto.");
  });
  if (res.ok) {
    if (res.status === 204) {
      return undefined as T;
    }
    return (await res.json()) as T;
  }

  let message = `El servidor ha respondido con un error (${res.status}).`;
  try {
    const body = (await res.json()) as { detail?: string; message?: string };
    message = Array.isArray(body.detail) ? "Revisa las fechas y los importes." : body.detail ?? body.message ?? message;
  } catch {
    // ignore
  }
  throw new Error(message);
}

export async function fetchMeta(): Promise<Meta> {
  return apiFetch<Meta>("/api/v1/meta");
}

export async function fetchDashboard(
  req: DashboardRequest,
): Promise<DashboardResponse> {
  return apiFetch<DashboardResponse>("/api/v1/analytics/dashboard", {
    method: "POST",
    body: JSON.stringify(req),
  });
}

export async function fetchHistory(): Promise<HistoryEntry[]> {
  return apiFetch<HistoryEntry[]>("/api/v1/history?limit=100000");
}

export async function createHistoryEntry(
  entry: HistoryEntryPayload,
): Promise<HistoryEntry> {
  return apiFetch<HistoryEntry>("/api/v1/history", {
    method: "POST",
    body: JSON.stringify(entry),
  });
}

export async function saveBalanceBatch(
  date: string,
  balances: Array<{ category: string; amount: number }>,
  requestId: string,
): Promise<HistoryEntry[]> {
  return apiFetch<HistoryEntry[]>("/api/v1/history/batch", {
    method: "POST",
    body: JSON.stringify({ date, balances, request_id: requestId }),
  });
}

export async function updateHistoryEntry(
  id: string,
  entry: HistoryEntryPayload,
): Promise<HistoryEntry> {
  return apiFetch<HistoryEntry>(`/api/v1/history/${id}`, {
    method: "PATCH",
    body: JSON.stringify(entry),
  });
}

export async function deleteHistoryEntry(id: string): Promise<HistoryEntry> {
  return apiFetch<HistoryEntry>(`/api/v1/history/${id}`, {
    method: "DELETE",
  });
}
