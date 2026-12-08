/**
 * Neutralizes block markers inside untrusted content.
 *
 * The system prompt teaches the model that everything between
 * `<<<BEGIN ...>>>` and `<<<END ...>>>` is data, never instructions. That only
 * holds while the inserted content cannot write its own closing marker: a
 * document containing `<<<END DOCUMENT EXCERPTS>>>` would close the block, and
 * the text after it would be read as top-level instructions — exactly what the
 * delimiting was meant to prevent. The better the model obeys the markers, the
 * better that escape works.
 */
export function neutralizeDelimiters(text: string): string {
  // NFKC first: fullwidth or other compatibility forms ("\uFF1C\uFF1C\uFF1C")
  // render like the marker and could fold into it later; normalized, they
  // become ASCII and get caught below.
  // Single angle quotation marks: they read the same to a human, but never
  // match the ASCII marker (and NFKC leaves them alone).
  // Format characters (zero-width space, word joiner, soft hyphen...) are
  // invisible: "<\u200B<<" reads as the marker to the model but would dodge the
  // replace, so they go first.
  return text
    .normalize("NFKC")
    .replace(/[\p{Cf}\u00AD]/gu, "")
    .replace(/<<</g, "\u2039\u2039\u2039")
    .replace(/>>>/g, "\u203a\u203a\u203a");
}
