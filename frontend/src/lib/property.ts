import type { Home, PropertyReport } from "../api/client";

/** Running costs per month, without the mortgage. */
export function monthlyCosts(home: Home) {
  return (home.ibi + home.insurance + home.maintenance) / 12 + home.community;
}

export function nextPayment(report: PropertyReport) {
  return report.payments.find((row) => row.date > report.today);
}

/** Rent minus costs and the ordinary instalment, for the whole property. */
export function monthlyFlow(report: PropertyReport) {
  const { home } = report;
  return home.rent - monthlyCosts(home) - (nextPayment(report) ? home.payment + home.postage : 0);
}

/** The part of an amount that belongs to the user. */
export function owned(home: Home, amount: number) {
  return amount * home.ownership / 100;
}

/** Constant instalment (French amortisation) that repays the loan in the given months. */
export function instalment(principal: number, rate: number, months: number) {
  if (!(principal > 0 && rate >= 0 && months >= 1)) return NaN;
  const monthly = rate / 1200;
  const payment = monthly ? principal * monthly / (1 - (1 + monthly) ** -months) : principal / months;
  return Math.ceil(payment * 100 - 1e-6) / 100;
}
