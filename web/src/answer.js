// Post-processing of model output (pure, unit-tested).

// v1 sometimes invents "(I can see from your training log: ...)" although the app collects no log: hide such lines.
export function cleanAnswer(t) {
  return t
    // invented "(I can see from your profile/training log/check-in ...)" asides
    .replace(/^[ \t]*\(?I can see from your [^\n]*$/gim, '')
    // persona/refusal boilerplate echoed inside an otherwise normal answer
    .replace(/^[^\n]*\b(?:you're|you are) the Fadi Haddad AI Assistant\b[^\n]*$/gim, '')
    .replace(/\n{3,}/g, '\n\n').trim();
}
