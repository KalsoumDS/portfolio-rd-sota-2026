/**
 * FinSight / Computer Vision R&D - Parseur CSV Strict pour Galerie d'Identités
 * Validation stricte : colonnes id/name/department/clearance, rejet des données non conformes
 */

/**
 * Parse un contenu CSV brut pour extraire une galerie d'identités enrôlées.
 * Format attendu : id, name, department, clearance (ou colonnes équivalentes détectées automatiquement).
 * Validation stricte : au moins 2 lignes (header + 1 identité), nom non vide.
 * @param {string} csvText
 * @returns {Array<Object>} [{ id, name, department, clearance }]
 */
function parseCsvGallery(csvText) {
  const lines = String(csvText || '')
    .trim()
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);

  if (lines.length < 2) {
    throw new Error(
      'CSV gallery invalide : au moins 2 lignes requises (header + 1 identité minimum).'
    );
  }

  const header = lines[0]
    .split(/[,;\t]/)
    .map((h) => h.trim().replace(/['"]/g, ''))
    .filter(Boolean);

  // --- 1. Identifier colonnes id, name, department, clearance ---
  let idColIdx = -1;
  let nameColIdx = -1;
  let deptColIdx = -1;
  let clearanceColIdx = -1;

  for (let c = 0; c < header.length; c++) {
    const h = header[c].toLowerCase();
    if (/^id$|^person_id$|^employee_id$|^badge$/i.test(h)) {
      idColIdx = c;
    } else if (/^name$|^nom$|^full_name$|^employee_name$/i.test(h)) {
      nameColIdx = c;
    } else if (/^department$|^departement$|^dept$|^service$/i.test(h)) {
      deptColIdx = c;
    } else if (/^clearance$|^acces$|^access$|^niveau$/i.test(h)) {
      clearanceColIdx = c;
    }
  }

  // Fallback heuristique si les noms ne correspondent pas
  if (nameColIdx === -1) nameColIdx = header.length > 1 ? 1 : 0;
  if (idColIdx === -1 && header.length > 2) idColIdx = header.length - 1;
  if (deptColIdx === -1 && header.length > 3) deptColIdx = 2;
  if (clearanceColIdx === -1 && header.length > 4) clearanceColIdx = 3;

  // --- 2. Parser les lignes ---
  const identities = [];

  for (let i = 1; i < lines.length; i++) {
    const parts = lines[i].split(/[,;\t]/).map((p) => p.trim().replace(/^['"]|['"]$/g, ''));
    if (parts.length < 2) continue;

    const name = nameColIdx >= 0 ? parts[nameColIdx] || '' : '';
    if (!name) continue;

    identities.push({
      id: idColIdx >= 0 ? String(parts[idColIdx] || `EMP-${String(i).padStart(3, '0')}`).trim() : `EMP-${String(i).padStart(3, '0')}`,
      name: String(name).trim(),
      department: deptColIdx >= 0 ? String(parts[deptColIdx] || 'N/A').trim() : 'N/A',
      clearance: clearanceColIdx >= 0 ? String(parts[clearanceColIdx] || 'Niveau 1').trim() : 'Niveau 1',
    });
  }

  if (identities.length === 0) {
    throw new Error(
      'Aucune identité valide extraite. Vérifiez que vos lignes contiennent un nom (min. 1 caractère).'
    );
  }

  return identities;
}

module.exports = {
  parseCsvGallery,
};
