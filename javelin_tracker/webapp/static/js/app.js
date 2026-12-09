const state = {
  group: 'week',
  summary: null,
  summaryRequest: null,
  sessions: [],
  chart: null,
  summaryTab: 'all',
  timelineFilter: 'all',
  searchQuery: '',
  athletes: [],
  plan: [],
  forecast: null,
  strengthLogs: [],
  strengthFilter: 'all',
  lastReport: null,
  teams: [],
  teamFilter: 'all',
};

const page = document.body.dataset.page || null;
const controllers = {
  dashboard: initDashboard,
  sessions: initSessions,
  logs: initLogs,
  player_logs: () => {},
  biomechanics: initBiomechanicsLab,
  analytics: initAnalytics,
  athletes: initAthletes,
  throwai: initTraining,
  weightroom: initWeightRoom,
  reports: initReports,
  quickstart: () => {},
};

async function ensureAthletes(force = false) {
  if (!force && state.athletes.length) {
    populateAthleteFields();
    return state.athletes;
  }
  try {
    const response = await fetch('/api/athletes');
    const data = await response.json();
    state.athletes = data.athletes || [];
    populateAthleteFields();
    return state.athletes;
  } catch (error) {
    console.error(error);
    showToast('Unable to load athletes.');
    return [];
  }
}

async function ensureTeams() {
  if (state.teams.length) {
    populateTeamFields();
    return state.teams;
  }
  try {
    const response = await fetch('/api/teams');
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || 'Unable to load teams.');
    }
    state.teams = data.teams || [];
    populateTeamFields();
    return state.teams;
  } catch (error) {
    console.error(error);
    showToast('Unable to load teams.');
    return [];
  }
}

function populateAthleteFields() {
  const selectOptions =
    '<option value="">Select athlete</option>' +
    state.athletes.map((athlete) => {
      const name = escapeHtml(athlete.name);
      return `<option value="${name}">${name}</option>`;
    }).join('');
  document.querySelectorAll('[data-athlete-select]').forEach((element) => {
    element.innerHTML = selectOptions;
    element.disabled = state.athletes.length === 0;
  });
  const datalist = document.getElementById('athleteOptions');
  if (datalist) {
    datalist.innerHTML = state.athletes
      .map((athlete) => `<option value="${escapeHtml(athlete.name)}"></option>`)
      .join('');
  }
}

function renderAthletesTable() {
  const tbody = document.getElementById('athletesTableBody');
  if (!tbody) {
    return;
  }
  const rows = state.athletes.filter((athlete) => {
    if (state.teamFilter && state.teamFilter !== 'all') {
      return (athlete.team || 'Unassigned').toLowerCase() === state.teamFilter.toLowerCase();
    }
    return true;
  });
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="7">No athletes yet — add one to start logging sessions.</td></tr>';
    return;
  }
  tbody.innerHTML = rows
    .map(
      (athlete) => `
        <tr data-athlete-id="${athlete.id}">
          <td data-label="Name"><button class="link-button" type="button">${escapeHtml(athlete.name)}</button></td>
          <td data-label="Team">${escapeHtml(athlete.team || 'Unassigned')}</td>
          <td data-label="Height (cm)">${athlete.height_cm ?? '—'}</td>
          <td data-label="Weight (kg)">${athlete.weight_kg ?? '—'}</td>
          <td data-label="BMI">${athlete.bmi != null ? formatNumber(athlete.bmi, 1) : '—'}</td>
          <td data-label="Bench 1RM">${athlete.bench_1rm_kg != null ? formatNumber(athlete.bench_1rm_kg, 1) + ' kg' : '—'}</td>
          <td data-label="Squat 1RM">${athlete.squat_1rm_kg != null ? formatNumber(athlete.squat_1rm_kg, 1) + ' kg' : '—'}</td>
        </tr>
      `
    )
    .join('');

  tbody.querySelectorAll('tr[data-athlete-id]').forEach((row) => {
    row.addEventListener('click', () => {
      const id = Number(row.dataset.athleteId);
      const athlete = state.athletes.find((a) => a.id === id);
      if (athlete) {
        fillAthleteForm(athlete);
        if (window.matchMedia('(max-width: 720px)').matches) {
          document.getElementById('athleteForm')?.scrollIntoView({ block: 'start' });
        }
      }
    });
  });

  const selectField = document.getElementById('athleteSelect');
  if (selectField) {
    const previous = selectField.value;
    selectField.innerHTML =
      '<option value="">Select athlete</option>' +
      state.athletes.map((athlete) => `<option value="${athlete.id}">${escapeHtml(athlete.name)}</option>`).join('');
    let selected = state.athletes.find((a) => String(a.id) === previous);
    if (!selected && state.athletes.length) {
      selected = state.athletes[0];
    }
    if (selected) {
      selectField.value = String(selected.id);
      fillAthleteForm(selected);
    }
  } else if (state.athletes[0]) {
    fillAthleteForm(state.athletes[0]);
  }
}

function fillAthleteForm(athlete) {
  const idField = document.getElementById('athleteId');
  const selectField = document.getElementById('athleteSelect');
  const heightField = document.getElementById('athleteHeight');
  const weightField = document.getElementById('athleteWeight');
  const bmiField = document.getElementById('athleteBmi');
  const benchField = document.getElementById('athleteBench');
  const squatField = document.getElementById('athleteSquat');
  const notesField = document.getElementById('athleteNotes');
  const teamField = document.getElementById('athleteTeam');
  if (!idField) {
    return;
  }
  idField.value = athlete.id;
  if (selectField) {
    selectField.value = String(athlete.id);
  }
  if (teamField) {
    const match = state.teams.find((team) => team.id === athlete.team_id) || null;
    const value = match ? match.id : athlete.team_id;
    teamField.value = value || '';
  }
  if (heightField) heightField.value = athlete.height_cm ?? '';
  if (weightField) weightField.value = athlete.weight_kg ?? '';
  if (bmiField) bmiField.value = athlete.bmi != null ? formatNumber(athlete.bmi, 1) : '';
  if (benchField) benchField.value = athlete.bench_1rm_kg ?? '';
  if (squatField) squatField.value = athlete.squat_1rm_kg ?? '';
  if (notesField) notesField.value = athlete.notes ?? '';
}

async function saveAthleteProfile(formData) {
  const id = formData.get('id');
  if (!id) {
    showToast('Select an athlete first.');
    return;
  }
  clearFieldErrors(document.getElementById('athleteForm'));
  const payload = Object.fromEntries(formData.entries());
  try {
    const response = await fetch(`/api/athletes/${id}/profile`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || 'Unable to save profile.');
    }
    const updated = data.athlete;
    // Update state
    const idx = state.athletes.findIndex((a) => a.id === updated.id);
    if (idx >= 0) {
      state.athletes[idx] = updated;
    } else {
      state.athletes.push(updated);
    }
    renderAthletesTable();
    fillAthleteForm(updated);
    populateAthleteFields();
    showToast('Athlete profile updated.', 'success');
  } catch (error) {
    console.error(error);
    showToast(error.message || 'Unable to save profile.', 'error');
  }
}

window.addEventListener('DOMContentLoaded', () => {
  const menuToggle = document.getElementById('workspaceMenuToggle');
  if (menuToggle) {
    document.body.classList.add('workspace-menu-ready');
    menuToggle.addEventListener('click', () => {
      menuToggle.setAttribute('aria-expanded', String(menuToggle.getAttribute('aria-expanded') !== 'true'));
    });
  }
  if (!page || !(page in controllers)) {
    return;
  }
  bindCommonInteractions();
  controllers[page]();
});

function bindCommonInteractions() {
  document.querySelectorAll('[data-summary-toggle]').forEach((button) => {
    button.addEventListener('click', async () => {
      if (button.dataset.summaryToggle === state.group) {
        return;
      }
      document
        .querySelectorAll('[data-summary-toggle]')
        .forEach((el) => {
          el.classList.toggle('active', el === button);
          el.setAttribute('aria-pressed', String(el === button));
        });
      state.group = button.dataset.summaryToggle;
      await Promise.all([loadSummary(), refreshCliSummary()]);
    });
  });

  document.querySelectorAll('[data-tab]').forEach((button) => {
    button.addEventListener('click', () => {
      state.summaryTab = button.dataset.tab;
      document
        .querySelectorAll('[data-tab]')
        .forEach((el) => el.classList.toggle('active', el === button));
      renderSummaryTable();
    });
  });

  const filter = document.getElementById('timelineFilter');
  if (filter) {
    filter.addEventListener('change', () => {
      state.timelineFilter = filter.value;
      renderTimeline();
      renderSessionsTable();
    });
  }

  const search = document.getElementById('sessionsSearch');
  if (search) {
    search.addEventListener('input', () => {
      state.searchQuery = search.value.trim().toLowerCase();
      renderSessionsTable();
    });
  }

  document.querySelectorAll('[data-team-filter]').forEach((filter) => {
    filter.addEventListener('change', () => {
      state.teamFilter = filter.value || 'all';
      renderSessionsTable();
      renderTimeline();
      if (page === 'dashboard') {
        renderDashboardRecentSessions();
        loadSummary();
      }
      if (page === 'athletes') {
        renderAthletesTable();
      }
    });
  });

  const strengthFilter = document.getElementById('strengthFilter');
  if (strengthFilter) {
    strengthFilter.addEventListener('change', () => {
      state.strengthFilter = strengthFilter.value;
      renderStrengthLogs();
    });
  }

  const form = document.getElementById('sessionForm');
  if (form) {
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const payload = Object.fromEntries(buildFormDataWithAthlete(form).entries());
      if (!payload.event) {
        showToast('Event is required to log a session.', 'error');
        return;
      }
      setFormStatus('Saving...');
      const mode = event.submitter?.dataset?.mode || 'stay';
      const submitButton = event.submitter;
      if (submitButton) {
        submitButton.disabled = true;
        const originalText = submitButton.textContent;
        submitButton.dataset.originalText = originalText;
        submitButton.textContent = 'Saving...';
      }
      if (!validateSessionForm(form, payload)) {
        setFormStatus('Fix the highlighted fields');
        if (submitButton) {
          submitButton.disabled = false;
          submitButton.textContent = submitButton.dataset.originalText || 'Save';
        }
        return;
      }
      try {
        const response = await fetch('/api/sessions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.error || 'Unable to save session.');
        }
        const teamField = form.querySelector('select[name="team"]');
        const eventField = form.querySelector('input[name="event"]');
        if (teamField) {
          localStorage.setItem('lastTeam', teamField.value || '');
        }
        if (eventField) {
          localStorage.setItem('lastEvent', eventField.value || '');
        }
        if (mode === 'new') {
          const keep = {
            date: form.querySelector('input[name="date"]')?.value || '',
            team: teamField?.value || '',
            event: eventField?.value || '',
          };
          form.reset();
          if (keep.date) form.querySelector('input[name="date"]')?.setAttribute('value', keep.date);
          if (teamField && keep.team) teamField.value = keep.team;
          if (eventField && keep.event) eventField.value = keep.event;
          prefillWeekday(new Date().getDay());
          form.querySelector('[data-logged-athlete-select]')?.focus();
        } else {
          showToast('Session saved and analytics refreshed.', 'success');
        }
        await Promise.all([loadSummary(), loadSessions()]);
      } catch (error) {
        console.error(error);
        showToast(error.message || 'An unexpected error occurred.', 'error');
      } finally {
        setFormStatus('Ready');
        if (submitButton) {
          submitButton.disabled = false;
          submitButton.textContent = submitButton.dataset.originalText || 'Save';
        }
      }
    });
  }

  document.querySelectorAll('[data-scroll-target]').forEach((button) => {
    button.addEventListener('click', () => {
      const target = document.querySelector(button.dataset.scrollTarget);
      target?.scrollIntoView({ behavior: 'smooth' });
    });
  });

  document.querySelectorAll('.floating-card').forEach((card) => {
    card.addEventListener('mousemove', (event) => {
      const rect = card.getBoundingClientRect();
      const x = (event.clientX - rect.left) / rect.width;
      const y = (event.clientY - rect.top) / rect.height;
      card.style.transform = `translateY(-4px) rotateX(${(0.5 - y) * 6}deg) rotateY(${(x - 0.5) * 6}deg)`;
    });
    card.addEventListener('mouseleave', () => {
      card.style.transform = '';
    });
  });

  const cliButton = document.getElementById('refreshCliSummary');
  if (cliButton) {
    cliButton.addEventListener('click', () => refreshCliSummary());
  }

  document.addEventListener('click', (event) => {
    const target = event.target.closest('[data-delete-session]');
    if (target) {
      deleteSession(target.dataset.deleteSession);
    }
    const toggle = event.target.closest('[data-toggle-strength]');
    if (toggle) {
      toggleStrengthGroup(toggle.dataset.toggleStrength, toggle);
    }
    const logButton = event.target.closest('[data-plan-log]');
    if (logButton) {
      logPlanRow(logButton.dataset.planLog);
    }
  });

  document.addEventListener('change', (event) => {
    const select = event.target.closest('[data-logged-athlete-select]');
    if (select) {
      toggleLoggedAthleteInput(select);
    }
  });

  // Lightweight tooltip toggles for info-tip elements
  const tipTargets = document.querySelectorAll('.info-tip');
  tipTargets.forEach((tip) => {
    tip.setAttribute('tabindex', '0');
    tip.addEventListener('click', () => {
      const isOpen = tip.dataset.open === 'true';
      document.querySelectorAll('.info-tip[data-open="true"]').forEach((el) => (el.dataset.open = 'false'));
      tip.dataset.open = isOpen ? 'false' : 'true';
    });
    tip.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        tip.click();
      }
    });
  });
  document.addEventListener('click', (event) => {
    if (!event.target.closest('.info-tip')) {
      document.querySelectorAll('.info-tip[data-open="true"]').forEach((el) => (el.dataset.open = 'false'));
    }
  });

  document.querySelectorAll('[data-nav]').forEach((element) => {
    element.addEventListener('click', () => {
      const target = element.dataset.nav;
      if (target) {
        window.location.href = target;
      }
    });
  });

  const filterToggle = document.getElementById('filterToggle');
  if (filterToggle) {
    const bar = document.querySelector('.filter-bar.collapsible');
    filterToggle.addEventListener('click', () => {
      if (bar) {
        bar.classList.toggle('is-open');
      }
    });
  }

  const dailyPlanForm = document.getElementById('dailyPlanForm');
  if (dailyPlanForm) {
    dailyPlanForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      await requestDailyPlan(new FormData(dailyPlanForm));
    });
  }

  document.querySelectorAll('[data-lift-form]').forEach((form) => {
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      await submitLift(buildFormDataWithAthlete(form), { statusId: form.dataset.statusTarget, form });
    });
  });

  const forecastForm = document.getElementById('forecastForm');
  if (forecastForm) {
    forecastForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      await requestForecast(new FormData(forecastForm));
    });
  }

  const templateSelect = document.getElementById('sessionTemplate');
  if (templateSelect) {
    templateSelect.addEventListener('change', () => applySessionTemplate(templateSelect.value));
  }
  document.querySelectorAll('[data-template]').forEach((button) => {
    button.addEventListener('click', () => applySessionTemplate(button.dataset.template));
  });
  const openTemplate = document.getElementById('openTemplateSelect');
  if (openTemplate && templateSelect) {
    openTemplate.addEventListener('click', () => {
      templateSelect.scrollIntoView({ behavior: 'smooth', block: 'center' });
      templateSelect.focus();
    });
  }
  const duplicateBtn = document.getElementById('duplicateSession');
  if (duplicateBtn) {
    duplicateBtn.addEventListener('click', () => duplicateLastSession());
  }
  const quickAddBtn = document.getElementById('quickAddSession');
  if (quickAddBtn) {
    quickAddBtn.addEventListener('click', () => prefillWeekday(new Date().getDay()));
  }
  const prefillMonday = document.getElementById('prefillMonday');
  if (prefillMonday) {
    prefillMonday.addEventListener('click', () => prefillWeekday(1));
  }
  const rosterImportForm = document.getElementById('rosterImportForm');
  if (rosterImportForm) {
    rosterImportForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      await importCsv(rosterImportForm, '/api/import/roster', 'rosterImportStatus');
    });
  }
  const sessionImportForm = document.getElementById('sessionImportForm');
  if (sessionImportForm) {
    sessionImportForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      await importCsv(sessionImportForm, '/api/import/sessions', 'sessionImportStatus');
      await loadSessions();
    });
  }
}

async function initDashboard() {
  if (!document.getElementById('dashboardData')) return;
  await Promise.all([loadSummary(), loadSessions(), ensureTeams()]);
}

async function initSessions() {
  await Promise.all([loadSessions(), ensureAthletes(), ensureTeams()]);
  const dateInput = document.querySelector('#sessionForm input[name="date"]');
  if (dateInput && !dateInput.value) {
    const today = new Date();
    dateInput.value = formatInputDate(today);
  }
  applyLastSelections();
}

async function initLogs() {
  await Promise.all([loadSessions(), loadStrengthLogs(), ensureAthletes(), ensureTeams()]);
  renderStrengthLogs();
}

async function initAnalytics() {
  await Promise.all([loadSummary(), loadSessions(), ensureAthletes(), ensureTeams()]);
  await refreshCliSummary();
}

async function initTraining() {
  await ensureAthletes();
}

async function initReports() {
  await Promise.all([loadSummary(), refreshCliSummary(), ensureAthletes(), ensureTeams()]);
  prefillReportFormDefaults();
  updateLastReportCard();
  const form = document.getElementById('weeklyReportForm');
  if (form) {
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      await requestWeeklyReport(new FormData(form));
    });
  }
}

function initBiomechanicsLab() {
  void ensureAthletes();

  const dropzone = document.getElementById('biomechDropzone');
  const browseButton = document.getElementById('biomechBrowseButton');
  const fileInput = document.getElementById('biomechFileInput');
  const analyzeButton = document.getElementById('biomechAnalyzeButton');
  const resetButton = document.getElementById('biomechResetButton');
  const athleteInput = document.getElementById('biomechLabAthlete');
  const dateInput = document.getElementById('biomechLabDate');
  const bestInput = document.getElementById('biomechLabBest');
  const selectedFileLabel = document.getElementById('biomechSelectedFile');
  const manualModeCheckbox = document.getElementById('biomechManualMode');
  const sessionLink = document.getElementById('biomechSessionLink');
  const resultsPanel = document.getElementById('biomechResultsPanel');
  const viewerRoot = document.getElementById('biomechanicsViewerRoot');
  const progressPanel = document.getElementById('biomechLabProgress');
  const progressFill = document.getElementById('biomechLabProgressFill');
  const progressStatus = document.getElementById('biomechLabStatus');
  const manualPanel = document.getElementById('manualMarkerPanel');
  const manualVideo = document.getElementById('manualMarkerVideo');
  const manualCanvas = document.getElementById('manualMarkerCanvas');
  const manualPlay = document.getElementById('manualMarkerPlay');
  const manualSeek = document.getElementById('manualMarkerSeek');
  const manualSelect = document.getElementById('manualMarkerSelect');
  const manualSaveFrameBtn = document.getElementById('manualMarkerSaveFrame');
  const manualClearBtn = document.getElementById('manualMarkerClear');
  const manualSubmitBtn = document.getElementById('manualMarkerSubmit');
  const manualStatus = document.getElementById('manualMarkerStatus');
  const manualJointOrder = [
    'waist',
    'left_shoulder',
    'right_shoulder',
    'left_elbow',
    'right_elbow',
    'left_wrist',
    'right_wrist',
    'left_knee',
    'right_knee',
    'left_ankle',
    'right_ankle',
  ];

  if (!dropzone || !fileInput || !analyzeButton || !resetButton || !athleteInput || !dateInput || !bestInput || !selectedFileLabel) {
    return;
  }

  const defaultAnalyzeLabel = analyzeButton.textContent || 'Analyze';

  if (dateInput && !dateInput.value) {
    const today = new Date();
    dateInput.value = formatInputDate(today);
  }

  let selectedFile = null;
  let busy = false;
  let currentSessionId = null;
  let currentJobId = null;
  let preparingMarkers = false;
  let progressTimer = null;
  let progressPollToken = 0;
  const manualFrames = new Map();
  const emptyLandmarks = () => Array(manualJointOrder.length).fill(null);
  let manualLandmarks = emptyLandmarks();
  let manualFpsGuess = 30;

  function clearProgressTimer() {
    if (progressTimer) {
      window.clearTimeout(progressTimer);
      progressTimer = null;
    }
  }

  function setProgress(message, percent) {
    if (!progressPanel || !progressFill || !progressStatus) {
      return;
    }
    progressPanel.style.display = 'block';
    if (message) {
      progressStatus.textContent = message;
    }
    const pct = Math.max(0, Math.min(100, Number(percent) || 0));
    progressFill.style.width = `${pct}%`;
    const bar = progressPanel.querySelector('.progress-bar');
    if (bar) {
      bar.setAttribute('aria-valuenow', String(pct));
    }
  }

  function hideProgress() {
    if (!progressPanel || !progressFill || !progressStatus) {
      return;
    }
    progressPanel.style.display = 'none';
    progressFill.style.width = '0%';
    progressStatus.textContent = 'Ready.';
    const bar = progressPanel.querySelector('.progress-bar');
    if (bar) {
      bar.setAttribute('aria-valuenow', '0');
    }
  }

  function updateControls() {
    const fileOk = Boolean(selectedFile);
    analyzeButton.disabled = busy || preparingMarkers || !fileOk;
    resetButton.disabled = busy || (!selectedFile && !currentSessionId);
    if (browseButton) browseButton.disabled = busy || preparingMarkers;
    if (manualModeCheckbox) manualModeCheckbox.disabled = busy || preparingMarkers;
    analyzeButton.textContent = busy ? 'Analyzing…' : defaultAnalyzeLabel;
  }

  function setSelectedFile(file) {
    selectedFile = file || null;
    if (!selectedFile) {
      selectedFileLabel.textContent = 'No file selected.';
      return;
    }
    const sizeMb = selectedFile.size ? selectedFile.size / (1024 * 1024) : 0;
    selectedFileLabel.textContent = `${selectedFile.name} (${formatNumber(sizeMb, 1)} MB)`;
  }

  function resetUi() {
    clearProgressTimer();
    progressPollToken += 1;
    busy = false;
    selectedFile = null;
    currentSessionId = null;
    currentJobId = null;
    preparingMarkers = false;
    manualFrames.clear();
    manualLandmarks = emptyLandmarks();
    setSelectedFile(null);
    fileInput.value = '';
    hideProgress();
    if (sessionLink) sessionLink.innerHTML = '';
    if (resultsPanel) resultsPanel.style.display = 'none';
    if (manualPanel) manualPanel.style.display = 'none';
    if (manualVideo) {
      manualVideo.pause();
      manualVideo.removeAttribute('src');
      manualVideo.load();
    }
    if (viewerRoot) {
      viewerRoot.dataset.sessionId = '';
      viewerRoot.dataset.athleteName = '';
      if (window.BiomechanicsViewer && typeof window.BiomechanicsViewer.unmount === 'function') {
        window.BiomechanicsViewer.unmount(viewerRoot);
      } else {
        viewerRoot.innerHTML = '';
      }
    }
    updateControls();
  }

  function isSupportedVideo(file) {
    const name = String(file?.name || '').toLowerCase();
    return name.endsWith('.mp4') || name.endsWith('.mov') || name.endsWith('.avi') || name.endsWith('.mkv');
  }

  function uploadWithProgress(url, formData, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', url);
      xhr.responseType = 'json';

      xhr.upload.addEventListener('progress', (event) => {
        if (!event.lengthComputable) return;
        const ratio = event.total > 0 ? event.loaded / event.total : 0;
        if (typeof onProgress === 'function') {
          onProgress(Math.max(0, Math.min(1, ratio)));
        }
      });

      xhr.addEventListener('load', () => {
        const status = xhr.status;
        const payload = xhr.response || null;
        if (status >= 200 && status < 300) {
          resolve(payload);
          return;
        }
        reject(new Error(payload?.error || 'Unable to upload video.'));
      });

      xhr.addEventListener('error', () => {
        reject(new Error('Network error while uploading video.'));
      });

      xhr.send(formData);
    });
  }

  function startProgressPolling(sessionId) {
    clearProgressTimer();
    const token = (progressPollToken += 1);
    let errors = 0;

    async function tick() {
      const query = currentJobId ? `?job_id=${encodeURIComponent(currentJobId)}` : '';
      try {
        const response = await fetch(`/api/sessions/${sessionId}/biomechanics/progress${query}`);
        const data = await response.json();
        if (token !== progressPollToken) return;
        if (!response.ok) {
          if (response.status >= 500) throw new Error(data.error);
          finishProgress(data.error || 'Could not check the analysis.');
          return;
        }
        errors = 0;

        const pctRaw = Number(data?.percent_complete);
        const pct = Number.isFinite(pctRaw) ? Math.max(0, Math.min(100, pctRaw)) : 0;
        const status = String(data?.status || '').toLowerCase();

        const mapped = 35 + (pct / 100) * 65;
        const label =
          status === 'complete'
            ? 'Complete.'
            : status === 'error'
              ? 'Failed.'
              : status === 'manual_pending'
                ? 'Awaiting manual markers…'
                : `Processing… ${pct.toFixed(0)}%`;
        setProgress(label, status === 'complete' ? 100 : mapped);

        if (status === 'complete' || status === 'error' || status === 'failed') {
          finishProgress(status === 'complete' ? '' : data?.error_message || 'Biomechanics processing failed.');
          return;
        }
      } catch {
        if (token !== progressPollToken) return;
        errors += 1;
        if (errors >= 4) {
          finishProgress('Could not check progress. Open session details to check again.');
          return;
        }
      }
      progressTimer = window.setTimeout(tick, 1500);
    }

    void tick();
  }

  function finishProgress(error) {
    busy = false;
    updateControls();
    setProgress(error || 'Analysis complete.', 100);
    showToast(error || 'Biomechanics analysis complete.', error ? 'error' : 'success');
  }

  function showAnalysis(sessionId, athleteName) {
    resultsPanel.style.display = 'block';
    if (viewerRoot) {
      viewerRoot.dataset.sessionId = sessionId;
      viewerRoot.dataset.athleteName = athleteName;
      const viewer = window.BiomechanicsViewer;
      if (viewer?.mount) {
        viewer.mount(viewerRoot, { sessionId, athleteName });
      } else {
        viewerRoot.textContent = 'The video viewer is loading. Use Open session details if it doesn’t appear.';
      }
    }
    resultsPanel.scrollIntoView({ block: 'start' });
  }

  async function startAnalysis() {
    if (busy) return;

    if (!selectedFile) {
      showToast('Drop a video file first.', 'error');
      return;
    }
    if (!isSupportedVideo(selectedFile)) {
      showToast('Unsupported file type. Use mp4/mov/avi/mkv.', 'error');
      return;
    }
    if (selectedFile.size > 100 * 1024 * 1024) {
      showToast('File too large (max 100MB).', 'error');
      return;
    }

    const athleteName = athleteInput.value.trim();
    if (!athleteName) {
      showToast('Enter the athlete’s name.', 'error');
      athleteInput.focus();
      return;
    }
    if (!bestInput.reportValidity()) return;
    const manualMode = Boolean(manualModeCheckbox?.checked);

    busy = true;
    updateControls();
    clearProgressTimer();
    setProgress(manualMode ? 'Creating session (manual)…' : 'Creating session…', 5);

    try {
      sessionLink && (sessionLink.textContent = 'Creating session…');
      const dateValue = (dateInput.value || '').trim();
      const payload = {
        athlete: athleteName,
        date: dateValue || undefined,
        event: 'javelin',
        best: bestInput.valueAsNumber,
        throws: null,
        rpe: null,
        duration_minutes: 0,
        tags: 'biomechanics',
      };

      const sessionResp = await fetch('/api/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const sessionData = await sessionResp.json();
      if (!sessionResp.ok) {
        throw new Error(sessionData.error || 'Unable to create session.');
      }
      const session = sessionData.session || {};
      const sessionId = String(session.id || '');
      if (!sessionId) {
        throw new Error('Session id missing from server response.');
      }
      currentSessionId = sessionId;

      if (sessionLink) {
        const link = document.createElement('a');
        link.href = `/sessions/${encodeURIComponent(sessionId)}`;
        link.textContent = 'Open session details';
        sessionLink.replaceChildren(link);
      }
      setProgress('Uploading video…', 15);

      const formData = new FormData();
      formData.append('file', selectedFile);
      if (manualMode) {
        formData.append('mode', 'manual');
      }

      const uploadResp = await uploadWithProgress(`/api/sessions/${sessionId}/upload-video`, formData, (ratio) => {
        const pct = 15 + ratio * 20;
        setProgress('Uploading video…', pct);
      });
      currentJobId = uploadResp?.video_id || currentJobId;

      if (manualMode) {
        showToast('Video uploaded. Add manual markers to start analysis.', 'info');
        preparingMarkers = true;
        busy = false;
        updateControls();
        setProgress('Awaiting manual markers…', 40);
        resultsPanel.style.display = 'block';
        setupManualMarkerUi(sessionId, uploadResp?.video_metadata);
        manualPanel.scrollIntoView({ block: 'start' });
      } else {
        showToast('Video uploaded. Biomechanics processing started.', 'success');
        setProgress('Processing video…', 35);
        showAnalysis(sessionId, athleteName);
        startProgressPolling(sessionId);
      }
    } catch (error) {
      console.error(error);
      showToast(error.message || 'Unable to start biomechanics analysis.', 'error');
      if (!currentSessionId && sessionLink) sessionLink.textContent = '';
      setProgress(`Error: ${error.message || 'Unable to start.'}`, 100);
      busy = false;
      updateControls();
    }
  }

  browseButton?.addEventListener('click', () => fileInput.click());

  athleteInput.addEventListener('input', updateControls);
  dateInput.addEventListener('change', updateControls);
  bestInput?.addEventListener('input', updateControls);

  fileInput.addEventListener('change', () => {
    const file = fileInput.files && fileInput.files.length ? fileInput.files[0] : null;
    setSelectedFile(file);
    updateControls();
  });

  analyzeButton.addEventListener('click', startAnalysis);
  resetButton.addEventListener('click', resetUi);

  const prevent = (event) => {
    event.preventDefault();
    event.stopPropagation();
  };

  dropzone.addEventListener('dragenter', (event) => {
    prevent(event);
    dropzone.classList.add('is-dragover');
  });
  dropzone.addEventListener('dragover', (event) => {
    prevent(event);
    dropzone.classList.add('is-dragover');
  });
  dropzone.addEventListener('dragleave', (event) => {
    prevent(event);
    dropzone.classList.remove('is-dragover');
  });
  dropzone.addEventListener('drop', (event) => {
    prevent(event);
    dropzone.classList.remove('is-dragover');
    const file =
      event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files.length
        ? event.dataTransfer.files[0]
        : null;
    if (!file || busy || preparingMarkers) return;
    setSelectedFile(file);
    updateControls();
  });

  hideProgress();
  updateControls();

  function manualFrameIndex() {
    return Math.round(manualVideo.currentTime * manualFpsGuess);
  }

  function manualImageBounds(width, height) {
    const scale = Math.min(width / manualVideo.videoWidth, height / manualVideo.videoHeight);
    const imageWidth = manualVideo.videoWidth * scale;
    const imageHeight = manualVideo.videoHeight * scale;
    return {
      left: (width - imageWidth) / 2,
      top: (height - imageHeight) / 2,
      width: imageWidth,
      height: imageHeight,
    };
  }

  function drawManualMarkers() {
    if (!preparingMarkers || !manualVideo.videoWidth) return;
    const bounds = manualVideo.getBoundingClientRect();
    const density = window.devicePixelRatio || 1;
    manualCanvas.width = Math.round(bounds.width * density);
    manualCanvas.height = Math.round(bounds.height * density);
    const ctx = manualCanvas.getContext('2d');
    ctx.scale(density, density);
    const image = manualImageBounds(bounds.width, bounds.height);
    manualLandmarks.forEach((point, idx) => {
      if (!point) return;
      const x = image.left + point.x * image.width;
      const y = image.top + point.y * image.height;
      ctx.beginPath();
      ctx.fillStyle = '#00c2ff';
      ctx.strokeStyle = '#101012';
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.font = '12px sans-serif';
      const label = manualJointOrder[idx].replace('_', ' ');
      const textX = Math.max(3, Math.min(x + 8, bounds.width - ctx.measureText(label).width - 3));
      const textY = Math.max(14, y - 8);
      ctx.strokeText(label, textX, textY);
      ctx.fillText(label, textX, textY);
    });
  }

  function updateManualControls() {
    const canEdit = preparingMarkers && !busy && manualVideo.paused && !manualVideo.seeking && manualVideo.readyState >= 2;
    const hasMarkers = manualLandmarks.some(Boolean);
    manualClearBtn.disabled = !canEdit || !hasMarkers;
    manualSaveFrameBtn.disabled = !canEdit || !hasMarkers;
    manualSubmitBtn.disabled = busy || manualFrames.size === 0;
    manualPlay.disabled = busy || !manualVideo.videoWidth;
    manualSeek.disabled = busy || !Number.isFinite(manualVideo.duration);
    manualPlay.textContent = manualVideo.paused ? 'Play' : 'Pause';
  }

  function setupManualMarkerUi(sessionId, metadata) {
    manualFrames.clear();
    manualLandmarks = emptyLandmarks();
    manualFpsGuess = Number(metadata?.fps) > 0 ? Number(metadata.fps) : 30;
    manualPanel.style.display = 'block';
    manualStatus.textContent = 'Pause or scrub to choose a frame.';
    manualSeek.value = '0';
    manualVideo.src = `/api/sessions/${encodeURIComponent(sessionId)}/biomechanics/video`;
    updateManualControls();
  }

  if (manualPanel && manualVideo && manualCanvas && manualPlay && manualSeek) {
    manualJointOrder.forEach((name, idx) => {
      manualSelect.add(new Option(name.replace('_', ' '), String(idx)));
    });

    manualVideo.addEventListener('loadedmetadata', () => {
      if (Number.isFinite(manualVideo.duration)) manualSeek.max = String(manualVideo.duration);
      manualSeek.step = String(1 / manualFpsGuess);
      updateManualControls();
      drawManualMarkers();
    });
    manualVideo.addEventListener('loadeddata', updateManualControls);
    manualVideo.addEventListener('error', () => {
      if (!preparingMarkers) return;
      manualStatus.textContent = 'This browser could not play the video. Try an H.264 MP4 for manual markers.';
      updateManualControls();
    });
    manualVideo.addEventListener('timeupdate', () => {
      manualSeek.value = String(manualVideo.currentTime);
    });
    manualVideo.addEventListener('seeked', () => {
      manualLandmarks = [...(manualFrames.get(manualFrameIndex())?.landmarks || emptyLandmarks())];
      drawManualMarkers();
      updateManualControls();
    });
    manualVideo.addEventListener('play', () => {
      manualLandmarks = emptyLandmarks();
      drawManualMarkers();
      updateManualControls();
    });
    manualVideo.addEventListener('pause', () => {
      manualLandmarks = [...(manualFrames.get(manualFrameIndex())?.landmarks || emptyLandmarks())];
      drawManualMarkers();
      updateManualControls();
    });

    if ('ResizeObserver' in window) {
      const observer = new ResizeObserver(drawManualMarkers);
      observer.observe(manualVideo);
    } else {
      window.addEventListener('resize', drawManualMarkers);
    }

    manualPlay.addEventListener('click', async () => {
      if (!manualVideo.paused) {
        manualVideo.pause();
        return;
      }
      try {
        await manualVideo.play();
      } catch {
        manualStatus.textContent = 'This browser could not play the video. Try an H.264 MP4 for manual markers.';
      }
    });

    manualSeek.addEventListener('input', () => {
      manualVideo.pause();
      manualVideo.currentTime = Number(manualSeek.value);
    });

    manualCanvas.addEventListener('click', (event) => {
      if (busy || !manualVideo.videoWidth || manualVideo.readyState < 2 || manualVideo.seeking) return;
      if (!manualVideo.paused) {
        manualVideo.pause();
        return;
      }
      const bounds = manualCanvas.getBoundingClientRect();
      const image = manualImageBounds(bounds.width, bounds.height);
      const x = (event.clientX - bounds.left - image.left) / image.width;
      const y = (event.clientY - bounds.top - image.top) / image.height;
      if (x < 0 || x > 1 || y < 0 || y > 1) return;
      const idx = Number(manualSelect.value);
      manualLandmarks[idx] = { x, y, z: 0, c: 1 };
      const next = manualLandmarks.findIndex((point, index) => index > idx && !point);
      if (next >= 0) manualSelect.selectedIndex = next;
      drawManualMarkers();
      updateManualControls();
    });

    manualClearBtn.addEventListener('click', () => {
      manualFrames.delete(manualFrameIndex());
      manualLandmarks = emptyLandmarks();
      manualSelect.selectedIndex = 0;
      manualStatus.textContent = `Frame cleared · ${manualFrames.size} saved.`;
      drawManualMarkers();
      updateManualControls();
    });

    manualSaveFrameBtn.addEventListener('click', () => {
      const frameIdx = manualFrameIndex();
      manualFrames.set(frameIdx, {
        frame_idx: frameIdx,
        timestamp_ms: manualVideo.currentTime * 1000,
        landmarks: manualLandmarks.map((point) => point ? [point.x, point.y, point.z, point.c] : null),
      });
      manualStatus.textContent = `Frame saved · ${manualFrames.size} saved.`;
      updateManualControls();
    });

    manualSubmitBtn.addEventListener('click', async () => {
      if (busy || !manualFrames.size) return;
      const sessionId = currentSessionId;
      busy = true;
      manualVideo.pause();
      updateControls();
      updateManualControls();
      manualStatus.textContent = 'Submitting manual markers…';
      try {
        const payload = {
          frames: [...manualFrames.values()],
          manual_joint_order: manualJointOrder,
          video_metadata: { width: manualVideo.videoWidth, height: manualVideo.videoHeight, fps: manualFpsGuess },
        };
        const resp = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/biomechanics/manual-landmarks`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || 'Could not submit markers.');
        currentJobId = data.job_id;
        preparingMarkers = false;
        manualPanel.style.display = 'none';
        setProgress('Analyzing manual markers…', 55);
        showAnalysis(sessionId, athleteInput.value.trim());
        startProgressPolling(sessionId);
      } catch (error) {
        busy = false;
        manualStatus.textContent = error.message || 'Could not submit markers.';
        updateControls();
        updateManualControls();
      }
    });
  }
}

async function initWeightRoom() {
  await Promise.all([ensureAthletes(), loadSessions(), loadStrengthLogs(), ensureTeams()]);
}

async function initAthletes() {
  const teamsReady = ensureTeams();
  bindTeamForm(teamsReady);
  try {
    const [response] = await Promise.all([fetch('/api/athletes/profiles'), teamsReady]);
    const data = await response.json();
    state.athletes = data.athletes || [];
    renderAthletesTable();
    populateLoggedAthleteSelects();
  } catch (error) {
    console.error(error);
    showToast('Unable to load athlete profiles.');
  }
  const form = document.getElementById('athleteForm');
  if (form) {
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      clearFieldErrors(form);
      await saveAthleteProfile(new FormData(form));
    });
  }
  const selectField = document.getElementById('athleteSelect');
  if (selectField) {
    selectField.addEventListener('change', () => {
      const id = Number(selectField.value);
      const athlete = state.athletes.find((a) => a.id === id);
      if (athlete) {
        fillAthleteForm(athlete);
      }
    });
  }
}

function bindTeamForm(teamsReady) {
  const form = document.getElementById('teamForm');
  if (!form) return;

  const button = form.querySelector('button[type="submit"]');
  const status = document.getElementById('teamFormStatus');
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (button.disabled) return;
    const name = form.elements.namedItem('name').value.trim();
    if (!name) {
      status.textContent = 'Team name is required.';
      status.classList.add('field-error');
      return;
    }

    button.disabled = true;
    status.classList.remove('field-error');
    status.textContent = 'Creating team…';
    try {
      await teamsReady;
      const response = await fetch('/api/teams', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name }),
      });
      if (response.redirected) {
        throw new Error('Sign in again to create a team.');
      }
      const data = await response.json().catch(() => null);
      if (!response.ok || !data?.team) {
        throw new Error(data?.error || 'Unable to create team.');
      }

      const team = data.team;
      if (!state.teams.some(({ id }) => id === team.id)) {
        state.teams.push(team);
        state.teams.sort((a, b) => a.name.localeCompare(b.name));
      }
      populateTeamFields();
      form.reset();
      status.textContent = `Team “${team.name}” is available in the Team menu.`;
    } catch (error) {
      status.textContent = error.message || 'Unable to create team.';
      status.classList.add('field-error');
    } finally {
      button.disabled = false;
    }
  });
}

async function loadSummary() {
  state.summaryRequest?.abort();
  const request = new AbortController();
  state.summaryRequest = request;
  const params = new URLSearchParams({ group: state.group });
  if (page === 'dashboard') params.set('team', state.teamFilter);
  try {
    const response = await fetch(`/api/summary?${params}`, { signal: request.signal });
    if (!response.ok) throw new Error('Unable to load summary.');
    const data = await response.json();
    if (request.signal.aborted) return;
    state.summary = data;
    renderStats();
    renderChart();
    renderSummaryTable();
    renderPersonalBests();
    renderRiskList();
    renderRiskList('trainingRiskList');
  } catch (error) {
    if (request.signal.aborted) return;
    console.error(error);
    showToast('Unable to load summary.');
    toggleChartPlaceholder(true, 'Unable to load performance history.');
    renderDashboardStatus('Unable to load saved sessions.');
  }
}

async function loadSessions() {
  try {
    const response = await fetch('/api/sessions');
    if (!response.ok) throw new Error('Unable to load sessions.');
    const data = await response.json();
    state.sessions = data.sessions || [];
    populateTimelineFilter();
    renderTimeline();
    renderSessionsTable();
    renderDashboardRecentSessions();
    renderTrainingTimeline();
    renderTagFocus();
    populateLoggedAthleteSelects();
    renderWeekPlanner();
  } catch (error) {
    console.error(error);
    showToast('Unable to load sessions.');
    const recent = document.getElementById('dashboardRecentSessions');
    if (recent) recent.innerHTML = '<li class="muted">Unable to load sessions.</li>';
  }
}

async function loadStrengthLogs() {
  try {
    const response = await fetch('/api/strength-logs');
    const data = await response.json();
    state.strengthLogs = data.logs || [];
    populateStrengthFilter();
    renderStrengthLogs();
  } catch (error) {
    console.error(error);
    showToast('Unable to load workout logs.');
  }
}

function renderStats() {
  if (!state.summary) {
    return;
  }
  const totals = state.summary.summary?.totals ?? {};
  const statSessions = document.getElementById('statSessions');
  if (statSessions) {
    statSessions.textContent = totals.sessions ?? 0;
  }
  const statThrows = document.getElementById('statThrows');
  if (statThrows) {
    statThrows.textContent = totals.throws ?? 0;
  }
  const statLoad = document.getElementById('statLoad');
  if (statLoad) {
    statLoad.textContent = `${formatNumber(totals.load, 1)} AU`;
  }
  const avgRpe = totals.averageRpe != null ? formatNumber(totals.averageRpe, 1) : '--';
  const statAvgRpe = document.getElementById('statAvgRpe');
  if (statAvgRpe) {
    statAvgRpe.textContent = avgRpe;
  }
  const statDateRange = document.getElementById('statDateRange');
  if (statDateRange) {
    const range = totals.dateRange;
    if (!range) {
      statDateRange.textContent = '';
    } else {
      const start = formatSessionDate(range.start);
      statDateRange.textContent = range.start === range.end
        ? start
        : `${start} to ${formatSessionDate(range.end)}`;
    }
  }
  const pb =
    state.summary.personalBest ||
    state.summary.personal_best ||
    state.summary.summary?.personalBest ||
    null;
  const statPb = document.getElementById('statPb');
  if (statPb) {
    statPb.textContent = pb ? `${formatNumber(pb.best)} m` : '--';
  }
  const statPbDate = document.getElementById('statPbDate');
  if (statPbDate) {
    statPbDate.textContent = pb ? `Set ${pb.date}` : 'Log a session to set a PB';
  }
  const heroPB = document.getElementById('heroPersonalBest');
  if (heroPB) {
    heroPB.textContent = pb ? `${formatNumber(pb.best)} m` : '—';
  }
  const heroPBDate = document.getElementById('heroPersonalBestDate');
  if (heroPBDate) {
    heroPBDate.textContent = pb ? `Set ${formatSessionDate(pb.date)}` : 'No mark recorded';
  }
  const heroSessions = document.getElementById('heroSessions');
  if (heroSessions) {
    heroSessions.textContent = totals.sessions ?? 0;
  }
  const heroLoad = document.getElementById('heroLoad');
  if (heroLoad) {
    heroLoad.textContent = `${formatNumber(totals.load, 1)} AU`;
  }
  const emptyMessage = state.teamFilter === 'all' ? 'No sessions logged yet.' : 'No sessions for this team.';
  renderDashboardStatus(totals.sessions ? '' : emptyMessage);
  renderSessionAverages();
}

function renderDashboardStatus(message) {
  const status = document.getElementById('dashboardStatus');
  const data = document.getElementById('dashboardData');
  if (!status || !data) return;

  status.textContent = message;
  status.hidden = !message;
  data.hidden = Boolean(message);
}

function renderChart() {
  const canvas = document.getElementById('performanceChart');
  if (!state.summary || !canvas) return;

  state.chart?.destroy();
  state.chart = null;
  const series = state.summary.series ?? [];
  if (!series.length) {
    toggleChartPlaceholder(true, 'Log sessions to see performance trends.');
    return;
  }
  if (!window.Chart) {
    toggleChartPlaceholder(true, 'Chart unavailable. Session details are available in Logs.');
    return;
  }

  toggleChartPlaceholder(false);
  const theme = getComputedStyle(canvas);
  const axisColor = theme.getPropertyValue('--muted').trim();
  const accent = theme.getPropertyValue('--accent').trim();
  const comparison = theme.getPropertyValue('--subtle').trim();
  state.chart = new window.Chart(canvas, {
    type: 'line',
    data: {
      labels: series.map((item) => formatChartPeriod(item.label)),
      datasets: [
        {
          label: 'Mean best (m)',
          data: series.map((item) => item.meanBest),
          borderColor: accent,
          backgroundColor: accent,
          tension: 0.28,
          borderWidth: 2,
          pointRadius: 3,
          yAxisID: 'distance',
        },
        {
          label: 'Median best (m)',
          data: series.map((item) => item.medianBest),
          borderColor: comparison,
          backgroundColor: comparison,
          borderDash: [5, 5],
          tension: 0.28,
          borderWidth: 1.5,
          pointRadius: 2,
          yAxisID: 'distance',
        },
        {
          label: 'Throws',
          data: series.map((item) => item.throwVolume),
          type: 'bar',
          backgroundColor: theme.getPropertyValue('--red-border').trim(),
          borderRadius: 4,
          maxBarThickness: 38,
          yAxisID: 'volume',
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        distance: {
          beginAtZero: true,
          grid: { color: theme.getPropertyValue('--border').trim() },
          ticks: { color: axisColor, maxTicksLimit: 6 },
          title: { display: true, text: 'Distance (m)', color: axisColor },
        },
        volume: {
          beginAtZero: true,
          position: 'right',
          grid: { display: false },
          ticks: { color: axisColor, precision: 0, maxTicksLimit: 6 },
          title: { display: true, text: 'Throws', color: axisColor },
        },
        x: { grid: { display: false }, ticks: { color: axisColor, maxRotation: 0 } },
      },
      plugins: {
        legend: {
          position: 'bottom',
          labels: { color: axisColor, usePointStyle: true, padding: 14 },
        },
        tooltip: { backgroundColor: theme.getPropertyValue('--bg').trim() },
      },
    },
  });
}

function formatChartPeriod(label) {
  if (state.group === 'month') {
    return formatSessionDate(`${label}-01`, { month: 'short', year: '2-digit' });
  }
  const [year, week] = label.split('-W').map(Number);
  const monday = new Date(Date.UTC(year, 0, 4));
  const daysFromMonday = (monday.getUTCDay() + 6) % 7;
  monday.setUTCDate(4 - daysFromMonday + (week - 1) * 7);
  return formatSessionDate(monday.toISOString(), { month: 'short', day: 'numeric' });
}

function renderSummaryTable() {
  if (!state.summary) {
    return;
  }
  const table = document.getElementById('summaryTable');
  const rows =
    state.summaryTab === 'all'
      ? state.summary.summary?.rollupRows
      : state.summary.summary?.rows;
  const riskTile = document.getElementById('riskAlertCount');
  if (riskTile) {
    const flaggedDates = Object.values(state.summary.summary?.highRiskDates ?? {});
    riskTile.textContent = flaggedDates.reduce((count, dates) => count + dates.length, 0);
  }
  if (!table) return;
  if (!rows || rows.length === 0) {
    table.innerHTML = '<tr><td colspan="12">No sessions logged yet.</td></tr>';
    return;
  }
  const formatter = (value, suffix = '') => {
    const formatted = formatNumber(value, 1);
    return formatted === '—' ? '—' : `${formatted}${suffix}`;
  };
  table.innerHTML = rows
    .map((row) => {
      const riskBadge = row.risk ? `<span class="tag">${row.risk}</span>` : '—';
      return `
        <tr>
          <td>${row.scope.toUpperCase()}</td>
          <td>${row.athlete || '—'}</td>
          <td>${row.event || '—'}</td>
          <td>${row.label}</td>
          <td>${row.sessions}</td>
          <td>${formatter(row.best, ' m')}</td>
          <td>${formatter(row.load, ' AU')}</td>
          <td>${row.throws}</td>
          <td>${formatter(row.acwrRolling)}</td>
          <td>${formatNumber(row.monotony, 2)}</td>
          <td>${formatNumber(row.strain, 0)}</td>
          <td>${riskBadge}</td>
        </tr>
      `;
    })
    .join('');
}

function renderPersonalBests(targetId = 'pbList') {
  const list = document.getElementById(targetId);
  if (!state.summary || !list) {
    return;
  }
  const entries = state.summary.summary?.personalBests || [];
  if (entries.length === 0) {
    list.innerHTML = '<li class="intel-card">No PBs logged yet.</li>';
    return;
  }
  list.innerHTML = entries
    .map(
      (entry) => `
        <li class="intel-card">
          <div class="intel-primary">${formatNumber(entry.best)} m</div>
          <div class="intel-meta">${escapeHtml(entry.athlete)} · ${escapeHtml(entry.event)}</div>
          <small>${escapeHtml(entry.date)}</small>
        </li>
      `
    )
    .join('');

}

function renderRiskList(targetId = 'riskList') {
  const list = document.getElementById(targetId);
  if (!state.summary || !list) {
    return;
  }
  const entries = state.summary.summary?.highRiskDates || {};
  const items = Object.entries(entries);
  if (items.length === 0) {
    const message = state.summary.summary?.totals?.sessions
      ? 'No high workload flags in the saved sessions.'
      : 'No sessions logged yet.';
    list.innerHTML = `<li class="intel-card">${message}</li>`;
    return;
  }
  list.innerHTML = items
    .map(([key, dates]) => {
      const [athlete, event] = key.split('|');
      const chips = dates.map((date) => `<span class="intel-chip">${escapeHtml(date)}</span>`).join('');
      return `
        <li class="intel-card">
          <div class="intel-meta">${escapeHtml(athlete)} · ${escapeHtml(event)}</div>
          <div class="intel-chips">${chips}</div>
        </li>
      `;
    })
    .join('');

}

function populateTimelineFilter() {
  const filter = document.getElementById('timelineFilter');
  if (!filter) {
    return;
  }
  const current = filter.value;
  const events = Array.from(
    new Set(state.sessions.map((session) => (session.event || '').toLowerCase()).filter(Boolean))
  );
  const options = ['all', ...events];
  filter.innerHTML = options
    .map((value) => `<option value="${value}">${value === 'all' ? 'All' : value}</option>`)
    .join('');
  filter.value = options.includes(current) ? current : 'all';
  state.timelineFilter = filter.value;
}

function populateLoggedAthleteSelects() {
  const sessionNames = state.sessions.map((session) => (session.athlete || '').trim()).filter(Boolean);
  const profileNames = (state.athletes || []).map((athlete) => athlete.name || '').filter(Boolean);
  const names = Array.from(new Set([...sessionNames, ...profileNames])).sort((a, b) => a.localeCompare(b));
  const options = ['<option value="">Select athlete</option>'];
  names.forEach((name) => {
    const escapedName = escapeHtml(name);
    options.push(`<option value="${escapedName}">${escapedName}</option>`);
  });
  options.push('<option value="__custom">Add new athlete…</option>');
  document.querySelectorAll('[data-logged-athlete-select]').forEach((select) => {
    const current = select.value;
    select.innerHTML = options.join('');
    if (current && names.includes(current)) {
      select.value = current;
    } else {
      select.value = '';
    }
    toggleLoggedAthleteInput(select);
  });
}

function populateTeamFields() {
  const optionsByName = {
    default: ['<option value="all">All teams</option>'],
    session: ['<option value="Unassigned">Unassigned</option>'],
    teamId: ['<option value="">Unassigned</option>'],
  };
  state.teams.forEach((team) => {
    const name = escapeHtml(team.name);
    optionsByName.default.push(`<option value="${name}">${name}</option>`);
    if (team.name !== 'Unassigned') {
      optionsByName.session.push(`<option value="${name}">${name}</option>`);
    }
    optionsByName.teamId.push(`<option value="${team.id}">${name}</option>`);
  });

  document.querySelectorAll('[data-team-select]').forEach((select) => {
    const current = select.value;
    let opts = optionsByName.default;
    if (select.name === 'team' && select.dataset.teamSelect !== 'optional') {
      opts = optionsByName.session;
    } else if (select.name === 'team_id') {
      opts = optionsByName.teamId;
    }
    select.innerHTML = opts.join('');
    if (current) {
      select.value = current;
    }
  });
  document.querySelectorAll('[data-team-filter]').forEach((filter) => {
    filter.innerHTML = optionsByName.default.join('');
    filter.value = state.teamFilter || 'all';
  });
}

function renderTimeline(targetId = 'sessionTimeline', limit = 12) {
  const container = document.getElementById(targetId);
  if (!container) {
    return;
  }
  const sessions = state.sessions
    .filter((session) => {
      if (state.timelineFilter === 'all') {
        return true;
      }
      return (session.event || '').toLowerCase() === state.timelineFilter;
    })
    .filter((session) => {
      if (state.teamFilter && state.teamFilter !== 'all') {
        return (session.team || 'Unassigned').toLowerCase() === state.teamFilter.toLowerCase();
      }
      return true;
    })
    .slice(0, limit);
  if (sessions.length === 0) {
    container.innerHTML = '<p>No sessions logged yet.</p>';
    return;
  }
  container.innerHTML = sessions
    .map((session) => {
      const tags = (session.tags || []).map((tag) => `<span class="tag">${tag}</span>`).join('');
      const throws = session.throws?.length ? `${session.throws.length} throws` : '—';
      const action =
        targetId === 'sessionTimeline'
          ? `<button class="table-action ghost" data-delete-session="${session.id}">Delete</button>`
          : '';
      return `
        <div class="timeline-card">
          <div class="timeline-left">
            <p class="timeline-label">Best</p>
            <h3>${formatNumber(session.best)} m</h3>
            <p class="muted">${session.event || 'event'} · ${escapeHtml(session.athlete || 'unknown')}</p>
            <small class="muted">${session.date}</small>
            <div class="tag-list">${tags}</div>
          </div>
          <div class="timeline-right">
            <div class="timeline-pill">RPE ${session.rpe ?? '—'}</div>
            <div class="timeline-pill">${throws}</div>
            <div class="timeline-pill">Load ${formatNumber(session.load, 1)} AU</div>
            ${action}
          </div>
        </div>
      `;
    })
    .join('');
}

function renderSessionsTable() {
  const table = document.getElementById('sessionsTable');
  if (!table) {
    return;
  }
  const tableElement = table.closest('table');
  const deletable = tableElement && tableElement.dataset.deletable === 'true';
  const query = state.searchQuery;
  const rows = state.sessions
    .filter((session) => {
      if (state.timelineFilter !== 'all') {
        return (session.event || '').toLowerCase() === state.timelineFilter;
      }
      return true;
    })
    .filter((session) => {
      if (state.teamFilter && state.teamFilter !== 'all') {
        return (session.team || 'Unassigned').toLowerCase() === state.teamFilter.toLowerCase();
      }
      return true;
    })
    .filter((session) => {
      if (!query) {
        return true;
      }
      const haystack = (
        `${session.date} ${session.athlete} ${session.event} ${(session.tags || []).join(' ')} ${session.team || ''}`
      ).toLowerCase();
      return haystack.includes(query);
    })
    .map((session) => {
      const actionCell = deletable
        ? `<td><button class="table-action" data-delete-session="${session.id}">Delete</button></td>`
        : '';
      const tags = (session.tags || []).join(', ');
      const volume = session.throws?.length || 0;
      const rpe = session.rpe ?? '—';
      const biomechRaw = (session.biomechanics_status || '').toString().trim().toLowerCase();
      const biomechLabel = biomechRaw ? biomechRaw[0].toUpperCase() + biomechRaw.slice(1) : '—';
      const biomechCell = session.id
        ? `<a class="table-action ghost" href="/sessions/${session.id}">${biomechLabel}</a>`
        : biomechLabel;
      return `
        <tr>
          <td data-label="Date">${session.date}</td>
          <td data-label="Athlete">${escapeHtml(session.athlete || '—')}</td>
          <td data-label="Team">${session.team || 'Unassigned'}</td>
          <td data-label="Event">${session.event || '—'}</td>
          <td data-label="Best">${formatNumber(session.best)} m</td>
          <td data-label="Volume">${volume}</td>
          <td data-label="RPE">${rpe}</td>
          <td data-label="Tags">${tags || '—'}</td>
          <td data-label="Load">${formatNumber(session.load, 1)} AU</td>
          <td data-label="Biomechanics">${biomechCell}</td>
          ${actionCell}
        </tr>
      `;
    });
  if (!rows.length) {
    const span = deletable ? 11 : 10;
    const message = state.sessions.length ? 'No sessions match these filters.' : 'No sessions logged yet.';
    table.innerHTML = `<tr><td colspan="${span}">${message}</td></tr>`;
  } else {
    table.innerHTML = rows.join('');
  }
}

function getWeekDates(date = new Date()) {
  const today = new Date(date);
  const day = today.getDay();
  const diff = day === 0 ? -6 : 1 - day; // Monday start
  const monday = new Date(today);
  monday.setHours(0, 0, 0, 0);
  monday.setDate(today.getDate() + diff);
  return Array.from({ length: 7 }, (_, index) => {
    const d = new Date(monday);
    d.setDate(monday.getDate() + index);
    return d;
  });
}

function formatInputDate(date) {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, '0');
  const day = String(date.getDate()).padStart(2, '0');
  return `${year}-${month}-${day}`;
}

function renderWeekPlanner() {
  const strip = document.getElementById('weekPlanner');
  if (!strip) return;
  const dates = getWeekDates();
  const weekKeys = new Set(dates.map((d) => formatInputDate(d)));
  const sessionsByDay = new Set();
  state.sessions.forEach((session) => {
    if (!session.date) return;
    const date = new Date(session.date);
    if (Number.isNaN(date.getTime())) return;
    const key = formatInputDate(date);
    if (weekKeys.has(key)) {
      sessionsByDay.add(key);
    }
  });
  strip.querySelectorAll('.week-day').forEach((button) => {
    const weekday = Number(button.dataset.weekday);
    const dateForDay = dates.find((d) => d.getDay() === weekday);
    const dateLabel = button.querySelector('.week-date');
    if (dateForDay && dateLabel) {
      dateLabel.textContent = dateForDay.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
      button.dataset.dateValue = formatInputDate(dateForDay);
      const hasSession = sessionsByDay.has(button.dataset.dateValue);
      button.classList.toggle('has-session', hasSession);
    }
    button.onclick = () => prefillWeekday(weekday);
  });
  updateSessionsEmptyState(sessionsByDay.size > 0);
}

function prefillWeekday(weekday) {
  const dates = getWeekDates();
  const target = dates.find((d) => d.getDay() === weekday);
  const dateInput = document.querySelector('#sessionForm input[name="date"]');
  if (target && dateInput) {
    dateInput.value = formatInputDate(target);
    dateInput.focus();
  }
}

function applyLastSelections() {
  const teamField = document.querySelector('#sessionForm select[name="team"]');
  const eventField = document.querySelector('#sessionForm input[name="event"]');
  if (teamField) {
    const lastTeam = localStorage.getItem('lastTeam');
    if (lastTeam) {
      teamField.value = lastTeam;
    }
  }
  if (eventField) {
    const lastEvent = localStorage.getItem('lastEvent');
    if (lastEvent) {
      eventField.value = lastEvent;
    }
  }
}

function updateSessionsEmptyState(hasSessionsThisWeek) {
  const empty = document.getElementById('sessionsEmptyState');
  if (!empty) return;
  empty.style.display = hasSessionsThisWeek ? 'none' : 'flex';
}

function applySessionTemplate(template) {
  if (!template) return;
  const best = document.querySelector('input[name="best"]');
  const throwsField = document.querySelector('input[name="throws"]');
  const rpe = document.querySelector('input[name="rpe"]');
  const duration = document.querySelector('input[name="duration_minutes"]');
  const tags = document.querySelector('input[name="tags"]');
  const notes = document.querySelector('textarea[name="notes"]');
  const technique = document.querySelector('input[name="technique"]');
  const presets = {
    tech: {
      tags: 'technique, drills',
      technique: 'Technical session',
    },
    heavy: {
      tags: 'strength, heavy throws',
      technique: 'Heavy throws',
    },
    comp: {
      tags: 'competition, meet',
      technique: 'Competition',
    },
  };
  if (template === 'last') {
    duplicateLastSession();
    return;
  }
  if (template === 'clear') {
    [best, throwsField, rpe, duration, tags, notes, technique].forEach((field) => field && (field.value = ''));
    return;
  }
  const preset = presets[template];
  if (!preset) return;
  tags && (tags.value = preset.tags);
  technique && (technique.value = preset.technique);
  if (best && !best.value) {
    best.focus();
  }
}

function duplicateLastSession() {
  if (!state.sessions.length) {
    showToast('No previous sessions to duplicate.');
    return;
  }
  const sorted = [...state.sessions].sort((a, b) => {
    const aDate = new Date(a.date || 0).getTime();
    const bDate = new Date(b.date || 0).getTime();
    return bDate - aDate;
  });
  const session = sorted[0];
  const form = document.getElementById('sessionForm');
  if (!form) return;
  const map = {
    athlete: session.athlete || '',
    event: session.event || '',
    date: session.date ? session.date.split('T')[0] : '',
    best: session.best ?? '',
    throws: Array.isArray(session.throws) ? session.throws.join(', ') : session.throws ?? '',
    rpe: session.rpe ?? '',
    duration_minutes: session.duration_minutes ?? '',
    team: session.team ?? '',
    implement_weight_kg: session.implement_weight_kg ?? '',
    technique: session.technique ?? '',
    fouls: session.fouls ?? '',
    tags: session.tags ? session.tags.join(', ') : '',
    notes: session.notes ?? '',
  };
  Object.entries(map).forEach(([name, value]) => {
    const field = form.querySelector(`[name="${name}"]`);
    if (field) {
      field.value = value;
    }
  });
  const select = form.querySelector('[data-logged-athlete-select]');
  if (select) {
    select.value = map.athlete;
    toggleLoggedAthleteInput(select);
  }
  showToast('Duplicated last session—review and save.');
}

function renderDashboardRecentSessions() {
  const target = document.getElementById('dashboardRecentSessions');
  if (!target) return;
  const recent = state.sessions
    .filter((session) => state.teamFilter === 'all' ||
      (session.team || 'Unassigned').toLowerCase() === state.teamFilter.toLowerCase())
    .sort((a, b) => (b.date || '').localeCompare(a.date || ''))
    .slice(0, 5);
  if (!recent.length) {
    target.innerHTML = '<li class="muted">No sessions in this view.</li>';
    return;
  }
  target.innerHTML = recent.map((session) => {
    const name = session.athlete || 'Athlete';
    const initials = name.trim().split(/\s+/).map((word) => word[0]).slice(0, 2).join('').toUpperCase();
    const event = session.event || 'Throw';
    const mark = session.best == null ? '—' : `${formatNumber(session.best)} m`;
    return `
      <li>
        <a class="recent-session" href="/sessions/${encodeURIComponent(session.id)}">
          <span class="recent-session__avatar" aria-hidden="true">${escapeHtml(initials)}</span>
          <span class="recent-session__description">
            <span class="recent-session__name">${escapeHtml(name)}</span>
            <span class="recent-session__meta">${escapeHtml(event)} · ${escapeHtml(formatSessionDate(session.date))}</span>
          </span>
          <strong class="recent-session__mark">${mark}</strong>
        </a>
      </li>`;
  }).join('');
}

function renderTrainingTimeline() {
  renderTimeline('trainingTimeline', 6);
}

function renderTagFocus() {
  const target = document.getElementById('tagFocus');
  if (!target) {
    return;
  }
  const counts = {};
  state.sessions.forEach((session) => {
    (session.tags || []).forEach((tag) => {
      const key = tag.toLowerCase();
      counts[key] = (counts[key] || 0) + 1;
    });
  });
  const entries = Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6);
  if (!entries.length) {
    target.innerHTML = '<li>No tags captured yet.</li>';
    return;
  }
  target.innerHTML = entries.map(([tag, value]) => `<li><strong>${tag}</strong> — ${value} mentions</li>`).join('');
}

async function refreshCliSummary() {
  const block = document.getElementById('cliSummaryText');
  if (!block) {
    return;
  }
  block.textContent = 'Loading session totals…';
  try {
    const response = await fetch(`/api/summary/table?group=${state.group}`);
    const data = await response.json();
    block.textContent = data.table || 'No sessions available to summarise.';
  } catch (error) {
    console.error(error);
    block.textContent = 'Unable to load CLI summary.';
  }
}

function showToast(message, type = 'info') {
  const toast = document.getElementById('appToast');
  if (!toast) return;
  toast.classList.remove('success', 'error');
  if (type === 'success') toast.classList.add('success');
  if (type === 'error') toast.classList.add('error');
  toast.textContent = message;
  toast.classList.add('show');
  setTimeout(() => {
    toast.classList.remove('show');
  }, 3500);
}

function setFormStatus(text) {
  const status = document.getElementById('formStatus');
  if (status) {
    status.textContent = text;
  }
}

function validateSessionForm(form, payload) {
  clearFieldErrors(form);
  const errors = [];
  if (!payload.athlete) {
    errors.push({ field: 'athlete', message: 'Athlete is required.' });
  }
  if (!payload.date) {
    errors.push({ field: 'date', message: 'Date is required.' });
  }
  if (!payload.event) {
    errors.push({ field: 'event', message: 'Event is required.' });
  }
  if (!payload.best && !payload.throws?.trim()) {
    errors.push({ field: 'best', message: 'Enter a best distance or list your throws.' });
  }
  if (payload.rpe) {
    const rpeValue = Number(payload.rpe);
    if (Number.isNaN(rpeValue) || rpeValue < 1 || rpeValue > 10) {
      errors.push({ field: 'rpe', message: 'Enter an RPE between 1 and 10.' });
    }
  }
  errors.forEach((error) => showFieldError(form, error.field, error.message));
  if (errors.length) {
    const first = form.querySelector(`[name="${errors[0].field}"]`);
    first?.focus();
    return false;
  }
  return true;
}

function showFieldError(form, fieldName, message) {
  const target = form.querySelector(`[data-error-for="${fieldName}"]`);
  const input = form.querySelector(`[name="${fieldName}"]`);
  if (target) {
    target.textContent = message;
  }
  if (input) {
    input.classList.add('input-error');
  }
}

function clearFieldErrors(form) {
  form.querySelectorAll('.field-error').forEach((el) => (el.textContent = ''));
  form.querySelectorAll('.input-error').forEach((el) => el.classList.remove('input-error'));
}

function toggleChartPlaceholder(show, message) {
  const placeholder = document.getElementById('chartPlaceholder');
  if (!placeholder) {
    return;
  }
  placeholder.classList.toggle('visible', Boolean(show));
  if (message) placeholder.textContent = message;
  const canvas = document.getElementById('performanceChart');
  if (canvas) canvas.hidden = Boolean(show);
}

function formatSessionDate(value, options = { month: 'short', day: 'numeric', year: 'numeric' }) {
  const date = new Date(value);
  if (!value || Number.isNaN(date.getTime())) return '—';
  return date.toLocaleDateString(undefined, { ...options, timeZone: 'UTC' });
}

function escapeHtml(value) {
  const node = document.createElement('span');
  node.textContent = String(value);
  return node.innerHTML.replaceAll('"', '&quot;');
}

function formatNumber(value, digits = 2) {
  if (value == null || value === '') {
    return '—';
  }
  const number = Number(value);
  if (Number.isNaN(number)) {
    return '—';
  }
  return number.toFixed(digits);
}

function populateStrengthFilter() {
  const filter = document.getElementById('strengthFilter');
  if (!filter) {
    return;
  }
  const athletes = Array.from(new Set(state.strengthLogs.map((log) => log.athlete).filter(Boolean)));
  const options = ['all', ...athletes];
  filter.innerHTML = options
    .map((name) => `<option value="${escapeHtml(name)}">${name === 'all' ? 'All' : escapeHtml(name)}</option>`)
    .join('');
  if (!options.includes(state.strengthFilter)) {
    state.strengthFilter = 'all';
  }
  filter.value = state.strengthFilter;
}

function renderStrengthLogs() {
  const table = document.getElementById('strengthTable');
  if (!table) {
    return;
  }
  const filtered = state.strengthLogs.filter((log) => {
    if (state.strengthFilter === 'all') {
      return true;
    }
    return (log.athlete || '').toLowerCase() === state.strengthFilter.toLowerCase();
  });
  if (!filtered.length) {
    table.innerHTML = '<tr><td colspan="6">No workout sets recorded yet.</td></tr>';
    return;
  }

  const rows = filtered
    .sort((a, b) => ((a.date || '') < (b.date || '') ? 1 : -1))
    .map((log) => {
      const date = (log.date?.split('T')[0] || log.date || '').split('T')[0] || '—';
      const sets = log.sets ?? 1;
      const reps = log.reps ?? '—';
      const volume = `${sets} × ${reps}`;
      return `
        <tr>
          <td data-label="Date">${date}</td>
          <td data-label="Athlete">${escapeHtml(log.athlete || '—')}</td>
          <td data-label="Lift">${log.exercise || '—'}</td>
          <td data-label="Sets × reps">${volume}</td>
          <td data-label="Load">${formatNumber(log.load_kg, 1)} kg</td>
          <td data-label="Notes">${log.notes || '—'}</td>
        </tr>
      `;
    });

  table.innerHTML = rows.join('');
}

function renderSessionAverages() {
  const block = document.getElementById('intelReadiness');
  if (!block) {
    return;
  }
  const totals = state.summary?.summary?.totals;
  if (!totals?.sessions) {
    block.textContent = 'No sessions logged yet.';
    return;
  }
  const avgLoad = totals.load / totals.sessions;
  const avgRpe = totals.averageRpe;
  block.innerHTML = `
    <p><strong>${formatNumber(avgLoad, 1)} AU</strong> average session load</p>
    <p>${avgRpe == null ? 'No RPE recorded.' : `<strong>${formatNumber(avgRpe, 1)}</strong> average RPE`}</p>
  `;
}

async function deleteSession(sessionId) {
  if (!sessionId) {
    return;
  }
  if (!window.confirm('Delete this session? This cannot be undone.')) {
    return;
  }
  try {
    const response = await fetch(`/api/sessions/${sessionId}`, { method: 'DELETE' });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || 'Unable to delete session.');
    }
    showToast('Session deleted.');
    await Promise.all([loadSessions(), loadSummary()]);
  } catch (error) {
    console.error(error);
    showToast(error.message || 'Unable to delete session.');
  }
}

function toggleLoggedAthleteInput(select) {
  const wrapper = select.closest('[data-athlete-select-wrapper]');
  if (!wrapper) {
    return;
  }
  const input = wrapper.querySelector('[data-logged-athlete-input]');
  if (select.value === '__custom') {
    wrapper.dataset.custom = 'true';
    if (input) {
      input.required = true;
      input.focus();
    }
  } else {
    wrapper.dataset.custom = 'false';
    if (input) {
      input.required = false;
    }
  }
}

function buildFormDataWithAthlete(form) {
  const formData = new FormData(form);
  const select = form.querySelector('[data-logged-athlete-select]');
  if (select) {
    let athleteValue = select.value;
    if (athleteValue === '__custom') {
      const customInput = form.querySelector('[data-logged-athlete-input]');
      athleteValue = customInput ? customInput.value.trim() : '';
    }
    formData.set('athlete', athleteValue);
  }
  return formData;
}

function toggleStrengthGroup(index, button) {
  const detailRow = document.querySelector(`.strength-detail-row[data-strength-group="${index}"]`);
  if (!detailRow) {
    return;
  }
  const isOpen = detailRow.classList.toggle('is-open');
  detailRow.style.display = isOpen ? 'table-row' : 'none';
  if (button) {
    button.textContent = isOpen ? 'Hide sets' : 'View sets';
  }
}

function logPlanRow(index) {
  const idx = Number(index);
  if (Number.isNaN(idx) || !state.plan[idx]) {
    return;
  }
  const athleteInput = document.getElementById('dailyPlanAthlete');
  const athlete = athleteInput ? athleteInput.value.trim() : '';
  if (!athlete) {
    showToast('Enter the athlete name for this plan first.');
    if (athleteInput) {
      athleteInput.focus();
    }
    return;
  }
  const row = document.querySelector(`.plan-log-row[data-plan-index="${idx}"]`);
  if (!row) {
    return;
  }
  const weightField = row.querySelector('input[name="weight_kg"]');
  const repsField = row.querySelector('input[name="reps"]');
  if (!weightField?.reportValidity() || !repsField?.reportValidity()) return;
  const item = state.plan[idx];
  const fd = new FormData();
  fd.set('athlete', athlete);
  fd.set('exercise', item.name || '');
  fd.set('weight_kg', weightField.value);
  fd.set('reps', repsField.value);
  submitLift(fd, { statusId: 'weightRoomLiftStatus' });
}

async function requestDailyPlan(formData) {
  const athlete = (formData.get('athlete') || '').trim();
  if (!athlete) {
    showToast('Select an athlete for the plan.');
    return;
  }
  const container = document.getElementById('dailyPlan');
  if (container) {
    container.textContent = 'Building plan...';
  }
  try {
    const response = await fetch('/api/training/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ athlete }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || 'Unable to build plan.');
    }
    state.plan = data.plan || [];
    renderDailyPlan();
  } catch (error) {
    console.error(error);
    if (container) {
      container.textContent = error.message || 'Unable to build plan.';
    }
  }
}

function renderDailyPlan() {
  const container = document.getElementById('dailyPlan');
  if (!container) {
    return;
  }
  if (!state.plan.length) {
    container.textContent = 'No plan available yet.';
    return;
  }
  const items = state.plan
    .map((item) => {
      const details = [];
      if (item.sets && item.reps) {
        details.push(`${item.sets} × ${item.reps}`);
      }
      if (item.target_weight_kg) {
        details.push(`${formatNumber(item.target_weight_kg, 1)} kg`);
      }
      if (item.target_distance_m) {
        details.push(`${formatNumber(item.target_distance_m)} m target`);
      }
      if (item.duration_minutes) {
        details.push(`${item.duration_minutes} min`);
      }
      if (item.duration_seconds) {
        details.push(`${item.duration_seconds}s`);
      }
      const meta = details.length ? `<span>${details.join(' • ')}</span>` : '';
      const notes = item.notes ? `<small>${item.notes}</small>` : '';
      return `<li><strong>${item.name}</strong>${meta}${notes}</li>`;
    })
    .join('');
  container.innerHTML = `<ul>${items}</ul>`;
  renderDailyPlanLogPanel();
}

async function submitLift(formData, options = {}) {
  const { statusId, form } = options;
  const status = statusId ? document.getElementById(statusId) : document.getElementById('liftStatus');
  if (status) {
    status.textContent = 'Logging set...';
  }
  const payload = Object.fromEntries(formData.entries());
  try {
    const response = await fetch('/api/training/log-lift', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || 'Unable to log set.');
    }
    if (status) {
      status.textContent = data.message || 'Set logged.';
    }
    if (form) {
      form.reset();
    }
    showToast(data.message || 'Set logged.');
    await loadStrengthLogs();
    await ensureAthletes(true);
  } catch (error) {
    console.error(error);
    if (status) {
      status.textContent = error.message || 'Unable to log set.';
    }
  }
}

function renderDailyPlanLogPanel() {
  const panel = document.getElementById('dailyPlanLogPanel');
  if (!panel) {
    return;
  }
  if (!state.plan.length) {
    panel.textContent = 'Generate a plan to unlock quick logging.';
    return;
  }
  const lifts = state.plan
    .map((item, index) => ({ item, index }))
    .filter(({ item }) => item.is_strength);
  if (!lifts.length) {
    panel.textContent = 'No strength exercises found in today’s plan.';
    return;
  }
  const rows = lifts
    .map(({ item, index }) => {
      const targetWeight = item.target_weight_kg != null ? formatNumber(item.target_weight_kg, 1) : '';
      const targetReps = item.reps || item.target_reps || '';
      const metaParts = [];
      if (item.sets && targetReps) {
        metaParts.push(`${item.sets} × ${targetReps}`);
      }
      if (targetWeight) {
        metaParts.push(`${targetWeight} kg`);
      }
      const meta = metaParts.length ? metaParts.join(' • ') : '';
      return `
        <li class="plan-log-row" data-plan-index="${index}">
          <div class="plan-log-main">
            <strong>${item.name}</strong>
            ${meta ? `<span>${meta}</span>` : ''}
          </div>
          <div class="plan-log-inputs">
            <label>
              <span>kg</span>
              <input type="number" step="any" min="0" name="weight_kg" required />
            </label>
            <label>
              <span>reps</span>
              <input type="number" min="1" name="reps" required />
            </label>
            <button type="button" class="table-action" data-plan-log="${index}">Log completed set</button>
          </div>
        </li>
      `;
    })
    .join('');
  panel.innerHTML = `<ul class="plan-log-list">${rows}</ul>`;
}

async function requestForecast(formData) {
  const output = document.getElementById('forecastOutput');
  if (output) {
    output.textContent = 'Running forecast...';
  }
  const athlete = (formData.get('athlete') || '').trim();
  const days = Number(formData.get('days') || 14);
  if (!athlete) {
    if (output) {
      output.textContent = 'Select an athlete first.';
    }
    return;
  }
  const metrics = ['throw_distance', 'session_load', 'bench_1rm', 'squat_1rm'];
  const results = [];
  let profileInfo = null;
  try {
    for (const metric of metrics) {
      const response = await fetch('/api/forecast', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ athlete, metric, days }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || `Unable to build forecast for ${metric}.`);
      }
      if (!profileInfo && data.profile) {
        profileInfo = data.profile;
      }
      results.push({ metric, forecast: data.forecast });
    }
    renderForecast(results, profileInfo);
  } catch (error) {
    console.error(error);
    if (output) {
      output.textContent = error.message || 'Unable to build forecast.';
    }
  }
}

async function requestWeeklyReport(formData) {
  const status = document.getElementById('weeklyReportStatus');
  if (status) {
    status.textContent = 'Generating PDF...';
  }
  const payload = Object.fromEntries(formData.entries());
  // Split events on comma if provided
  if (payload.events && typeof payload.events === 'string') {
    payload.events = payload.events
      .split(',')
      .map((e) => e.trim())
      .filter(Boolean);
  }
  try {
    const response = await fetch('/api/reports/weekly', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || 'Unable to generate report.');
    }
    const downloads = data.downloads || [];
    const message = `Generated ${downloads.length} PDF report${downloads.length === 1 ? '' : 's'}.`;
    if (status) {
      status.textContent = message || 'Report generated.';
    }
    state.lastReport = {
      athlete: payload.athlete || 'All athletes',
      weekEnding: payload.week_ending || '',
      timestamp: new Date().toISOString(),
      downloads,
    };
    updateLastReportCard();
    showToast(message || 'Report generated.');
  } catch (error) {
    console.error(error);
    if (status) {
      status.textContent = error.message || 'Unable to generate report.';
    }
  }
}

function prefillReportFormDefaults() {
  const form = document.getElementById('weeklyReportForm');
  if (!form) return;
  const weekEnding = form.querySelector('input[name="week_ending"]');
  if (weekEnding && !weekEnding.value) {
    weekEnding.value = getUpcomingSunday();
  }
  const athleteSelect = form.querySelector('select[name="athlete"]');
  if (athleteSelect && !athleteSelect.value) {
    const first = Array.from(athleteSelect.options).find((opt) => opt.value);
    if (first) {
      athleteSelect.value = first.value;
    }
  }
  const teamSelect = form.querySelector('select[name="team"]');
  if (teamSelect && !teamSelect.value && state.teams.length === 1) {
    teamSelect.value = state.teams[0].name;
  }
}

function getUpcomingSunday(date = new Date()) {
  const d = new Date(date);
  const day = d.getDay();
  const diff = (7 - day) % 7;
  d.setDate(d.getDate() + diff);
  return formatInputDate(d);
}

function updateLastReportCard() {
  const cardRecipient = document.getElementById('reportRecipient');
  const cardTime = document.getElementById('reportTimestamp');
  const downloads = document.getElementById('reportDownloads');
  if (!cardRecipient && !cardTime) return;
  if (!state.lastReport) return;
  if (cardRecipient) {
    cardRecipient.textContent = `${state.lastReport.athlete} · Week ending ${state.lastReport.weekEnding || '—'}`;
  }
  if (cardTime) {
    const time = new Date(state.lastReport.timestamp || new Date());
    cardTime.textContent = `Generated ${time.toLocaleString()}`;
  }
  if (downloads) {
    downloads.replaceChildren(...state.lastReport.downloads.map(({ name, url }) => {
      const item = document.createElement('li');
      const link = document.createElement('a');
      link.href = url;
      link.textContent = `Download ${name}`;
      item.append(link);
      return item;
    }));
  }
}



async function importCsv(form, endpoint, statusId) {
  const status = document.getElementById(statusId);
  const fileInput = form.querySelector('input[type="file"]');
  if (!fileInput || !fileInput.files.length) {
    if (status) status.textContent = 'Select a CSV file first.';
    return;
  }
  const formData = new FormData();
  formData.append('file', fileInput.files[0]);
  if (status) status.textContent = 'Uploading...';
  try {
    const response = await fetch(endpoint, { method: 'POST', body: formData });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || 'Import failed.');
    }
    if (status) status.textContent = `Imported ${data.created || 0} rows. ${
      data.errors?.length ? data.errors.length + ' errors' : 'No errors.'
    }`;
    showToast(status.textContent);
  } catch (error) {
    if (status) status.textContent = error.message || 'Import failed.';
    showToast(error.message || 'Import failed.');
  }
}

function renderForecast(resultSet, profile) {
  const output = document.getElementById('forecastOutput');
  if (!output) {
    return;
  }
  if (!resultSet || !resultSet.length) {
    output.innerHTML = '<div class="muted">No forecast available yet.</div>';
    return;
  }
  const profileBlock = profile
    ? `
      <div class="forecast-profile">
        <h4>${escapeHtml(profile.name)}</h4>
        <p class="muted small">Height: ${profile.height_cm ?? '—'} cm · Weight: ${profile.weight_kg ?? '—'} kg · BMI: ${
        profile.bmi != null ? formatNumber(profile.bmi, 1) : '—'
      }</p>
        <p class="muted small">Bench 1RM: ${
          profile.bench_1rm_kg != null ? formatNumber(profile.bench_1rm_kg, 1) + ' kg' : '—'
        } · Squat 1RM: ${profile.squat_1rm_kg != null ? formatNumber(profile.squat_1rm_kg, 1) + ' kg' : '—'}</p>
      </div>
    `
    : '';

  const sections = resultSet
    .map(({ metric, forecast }) => {
      const { model, trend, confidence, forecasts, blocked, eligible, reason, n_observations, min_observations } =
        forecast || {};
      const title = metric.replace('_', ' ').toUpperCase();
      const isBlocked = Boolean(blocked) || eligible === false || model === 'insufficient' || !(forecasts || []).length;
      if (isBlocked) {
        const have = Number.isFinite(Number(n_observations)) ? n_observations : 0;
        const need = Number.isFinite(Number(min_observations)) ? min_observations : 5;
        return `
          <div class="forecast-section is-blocked">
            <h5>${title}</h5>
            <p class="muted small">${escapeHtml(reason || 'More logged training days are needed for this metric.')}</p>
            <p class="muted small">Baseline: ${have} / ${need} unique training days for this athlete.</p>
          </div>
        `;
      }
      const summary = `
        <div class="forecast-summary">
          <span><strong>Model:</strong> ${model || 'n/a'}</span>
          <span><strong>Trend:</strong> ${trend || 'n/a'}</span>
          <span><strong>RMSE:</strong> ${confidence ?? 'n/a'}</span>
        </div>
      `;
      const rows = (forecasts || [])
        .map(([date, value]) => `<tr><td>${date}</td><td>${formatNumber(value)}</td></tr>`)
        .join('');
      return `
        <div class="forecast-section">
          <h5>${title}</h5>
          ${summary}
          <table class="forecast-table">
            <thead><tr><th>Day</th><th>Projected value</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
    })
    .join('');
  output.innerHTML = profileBlock + sections;
}
