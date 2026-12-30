import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import API from "../api/api";
import BrandLogo from "./BrandLogo";

const DECLINE = "Prefer not to say";
const FREQ = ["Rarely or never", "Sometimes", "Often", "Almost always"];
const STEP_NAMES = ["Account", "About you", "Check-in", "Preferences", "Your profile"];

const CATEGORY_COLORS = {
  life_context: "#55666E",
  stressor: "#B8801F",
  pattern: "#6A5BB0",
  coping: "#2B7A83",
  preference: "#3C6FB5",
};

const CATEGORY_LABELS = [
  { key: "life_context", label: "Life context" },
  { key: "stressor", label: "Stressors" },
  { key: "pattern", label: "Patterns" },
  { key: "coping", label: "Coping" },
  { key: "preference", label: "Preferences" },
];

const CHECK_IN_SECTIONS = [
  {
    title: "Emotional well-being",
    subtitle: "Think about the past few weeks.",
    safetyNotice: true,
    questions: [
      { key: "sad", label: "How often do you feel sad or emotionally low?", options: FREQ },
      { key: "anxious", label: "How often do you feel anxious or worried?", options: FREQ },
      { key: "overwhelmed", label: "How often do you feel overwhelmed?", options: FREQ },
      {
        key: "current_state",
        label: "How would you describe your emotional state right now?",
        options: ["Calm", "Okay", "Low", "Anxious", "Numb", "Mixed"],
      },
    ],
  },
  {
    title: "Stress and anxiety",
    subtitle: "How stress shows up for you.",
    questions: [
      {
        key: "stress_response",
        label: "How do you usually respond to stressful situations?",
        options: ["Face it head on", "Avoid it", "Freeze up", "Talk to someone", "Get irritable"],
      },
      { key: "worrying", label: "Do you experience excessive worrying?", options: FREQ },
      {
        key: "relax_difficulty",
        label: "How difficult is it for you to relax?",
        options: ["Easy", "A little hard", "Quite hard", "Very hard"],
      },
      {
        key: "stress_sources",
        label: "What are your major sources of stress?",
        multi: true,
        options: [
          "Academics",
          "Work",
          "Money",
          "Family",
          "Relationships",
          "Health",
          "Future plans",
          "Loneliness",
        ],
      },
    ],
  },
  {
    title: "Sleep and lifestyle",
    subtitle: "Your rhythm across a normal week.",
    questions: [
      {
        key: "sleep_hours",
        label: "How many hours do you usually sleep?",
        options: ["Under 5", "5 to 6", "7 to 8", "9 or more"],
      },
      { key: "irregular_sleep", label: "Do you experience irregular sleep patterns?", options: FREQ },
      {
        key: "energy",
        label: "How would you describe your daily energy levels?",
        options: ["Low", "Up and down", "Steady", "High"],
      },
      {
        key: "routine",
        label: "Do you maintain a regular daily routine?",
        options: ["No", "Somewhat", "Yes"],
      },
    ],
  },
  {
    title: "Relationships and support",
    subtitle: "The people around you.",
    questions: [
      {
        key: "communicate_emotions",
        label: "Do you feel comfortable communicating your emotions?",
        options: ["Yes", "Somewhat", "Not really", "No"],
      },
      {
        key: "connected",
        label: "Do you feel socially connected?",
        options: ["Yes", "Somewhat", "Not really", "No"],
      },
      {
        key: "maintain_relationships",
        label: "Do you have difficulty maintaining relationships?",
        options: FREQ,
      },
      {
        key: "support",
        label: "Do you have someone you can approach for emotional support?",
        options: ["Yes", "Maybe", "No"],
      },
    ],
  },
  {
    title: "Behavioural patterns",
    subtitle: "How you handle everyday friction.",
    questions: [
      {
        key: "plan_reaction",
        label: "How do you react when things do not go as planned?",
        options: ["Adapt quickly", "Get upset", "Overthink it", "Shut down"],
      },
      { key: "overthink", label: "Do you frequently overthink situations?", options: FREQ },
      { key: "concentrate", label: "Do you find it difficult to concentrate?", options: FREQ },
      {
        key: "cope",
        label: "How do you generally cope with difficult situations?",
        multi: true,
        options: [
          "Talking",
          "Exercise",
          "Music",
          "Journaling",
          "Sleeping",
          "Distraction",
          "Avoiding it",
        ],
      },
    ],
  },
  {
    title: "Personal history",
    subtitle: "Share only what feels comfortable. Every question can be skipped.",
    questions: [
      {
        key: "previous_support",
        label: "Have you previously sought psychological support?",
        options: ["Yes, currently", "Yes, in the past", "Never"],
      },
      {
        key: "life_changes",
        label: "Have you experienced significant life changes recently?",
        options: ["Yes", "No"],
      },
      {
        key: "recurring_challenges",
        label: "Are there recurring emotional challenges you would like help with?",
        multi: true,
        options: [
          "Low mood",
          "Anxiety",
          "Self-esteem",
          "Loneliness",
          "Anger",
          "Grief",
          "Focus",
          "Sleep",
        ],
      },
      {
        key: "goals_text",
        label: "What would you like to improve about your mental well-being?",
        type: "textarea",
        placeholder: "Optional. Write as much or as little as you like.",
      },
    ],
  },
];

const STYLE_TO_TONE = {
  "Empathetic conversation": "empathetic",
  "Structured guidance": "practical",
  "A mix of both": "calm",
};

function isAnswered(value) {
  if (value === null || value === undefined) return false;
  if (typeof value === "string") {
    const t = value.trim();
    return Boolean(t) && t !== DECLINE;
  }
  if (Array.isArray(value)) {
    return value.some((v) => isAnswered(v));
  }
  return true;
}

function countAnswered(obj, keys) {
  return keys.filter((k) => isAnswered(obj?.[k])).length;
}

function buildLocalNodes(about, checkIn, prefs) {
  const nodes = [];
  if (isAnswered(about.profession)) nodes.push({ label: about.profession, category: "life_context" });
  if (isAnswered(about.age)) nodes.push({ label: `Age ${about.age}`, category: "life_context" });
  if (isAnswered(about.marital)) nodes.push({ label: about.marital, category: "life_context" });

  (checkIn.stress_sources || [])
    .filter((v) => v !== DECLINE)
    .slice(0, 4)
    .forEach((v) => nodes.push({ label: v, category: "stressor" }));

  const high = new Set(["Often", "Almost always"]);
  const patterns = [];
  if (high.has(checkIn.sad) || checkIn.current_state === "Low") patterns.push("Low mood");
  if (high.has(checkIn.anxious) || high.has(checkIn.worrying) || checkIn.current_state === "Anxious") {
    patterns.push("Frequent worry");
  }
  if (high.has(checkIn.overwhelmed)) patterns.push("Feeling overwhelmed");
  if (["Quite hard", "Very hard"].includes(checkIn.relax_difficulty)) patterns.push("Hard to relax");
  if (high.has(checkIn.irregular_sleep)) patterns.push("Irregular sleep");
  if (checkIn.sleep_hours === "Under 5") patterns.push("Short sleep");
  if (checkIn.energy === "Low") patterns.push("Low energy");
  if (high.has(checkIn.overthink) || checkIn.plan_reaction === "Overthink it") patterns.push("Overthinking");
  if (high.has(checkIn.concentrate)) patterns.push("Trouble concentrating");
  if (checkIn.support === "No") patterns.push("Limited support");
  if (["Not really", "No"].includes(checkIn.connected)) patterns.push("Feeling disconnected");
  if (["Not really", "No"].includes(checkIn.communicate_emotions)) patterns.push("Hard to share feelings");
  patterns.slice(0, 6).forEach((v) => nodes.push({ label: v, category: "pattern" }));

  (checkIn.cope || [])
    .filter((v) => v !== DECLINE)
    .slice(0, 3)
    .forEach((v) => nodes.push({ label: v, category: "coping" }));

  if (isAnswered(prefs.style)) nodes.push({ label: prefs.style, category: "preference" });
  if (isAnswered(prefs.mood_tracking) && prefs.mood_tracking !== "Not now") {
    nodes.push({ label: `Mood check: ${prefs.mood_tracking}`, category: "preference" });
  }
  (prefs.focus_areas || [])
    .filter((v) => v !== DECLINE)
    .slice(0, 2)
    .forEach((v) => nodes.push({ label: `Goal: ${v}`, category: "preference" }));

  return nodes;
}

function ChipGroup({ options, value, multi = false, onChange, darkMode }) {
  const allOptions = [...options, DECLINE];
  const selectedList = Array.isArray(value) ? value : [];

  const handleClick = (option) => {
    if (!multi) {
      onChange(value === option ? "" : option);
      return;
    }
    if (option === DECLINE) {
      onChange(selectedList.includes(DECLINE) ? [] : [DECLINE]);
      return;
    }
    const withoutDecline = selectedList.filter((item) => item !== DECLINE);
    if (withoutDecline.includes(option)) {
      onChange(withoutDecline.filter((item) => item !== option));
    } else {
      onChange([...withoutDecline, option]);
    }
  };

  return (
    <div className="flex flex-wrap gap-2">
      {allOptions.map((option) => {
        const isDecline = option === DECLINE;
        const active = multi ? selectedList.includes(option) : value === option;

        let cls =
          "px-3.5 py-2 rounded-full text-sm transition border cursor-pointer focus:outline-none focus:ring-2 focus:ring-[#7FB7BD] ";
        if (active) {
          cls += isDecline
            ? "bg-[#5A6E76] text-white border-[#5A6E76]"
            : "bg-[#13262D] text-white border-[#13262D]";
        } else if (isDecline) {
          cls += darkMode
            ? "bg-transparent text-gray-300 border-dashed border-gray-500 hover:border-gray-300"
            : "bg-transparent text-[#5A6E76] border-dashed border-[#CBD6DA] hover:border-[#5A6E76]";
        } else {
          cls += darkMode
            ? "bg-[#0f172a] text-gray-100 border-gray-600 hover:border-[#2B7A83]"
            : "bg-white text-[#13262D] border-[#CBD6DA] hover:border-[#2B7A83]";
        }

        return (
          <button
            key={option}
            type="button"
            aria-pressed={active}
            onClick={() => handleClick(option)}
            className={cls}
          >
            {option}
          </button>
        );
      })}
    </div>
  );
}

function RadialMemoryGraph({ firstName, nodes, darkMode }) {
  if (!nodes.length) {
    return (
      <div
        className={`rounded-xl border border-dashed p-6 text-center text-sm ${
          darkMode ? "border-gray-600 text-gray-400" : "border-[#CBD6DA] text-[#5A6E76]"
        }`}
      >
        Answer a few questions and your patterns will appear here.
      </div>
    );
  }

  const cx = 260;
  const cy = 200;
  const rx = 185;
  const ry = 135;

  return (
    <svg viewBox="0 0 520 400" className="w-full h-auto" role="img" aria-label="Starting memory graph">
      {nodes.map((node, i) => {
        const angle = (2 * Math.PI * i) / nodes.length - Math.PI / 2;
        const x = cx + rx * Math.cos(angle);
        const y = cy + ry * Math.sin(angle);
        const color = CATEGORY_COLORS[node.category] || "#55666E";
        const label = node.label.length > 20 ? `${node.label.slice(0, 18)}…` : node.label;
        return (
          <g key={`${node.category}-${node.label}-${i}`}>
            <line x1={cx} y1={cy} x2={x} y2={y} stroke={color} strokeOpacity="0.45" strokeWidth="1.8" />
            <circle cx={x} cy={y} r="7" fill={color} />
            <text
              x={x}
              y={y + (Math.sin(angle) > 0.35 ? 20 : -13)}
              textAnchor="middle"
              fontSize="11"
              fill={darkMode ? "#E2E8F0" : "#13262D"}
            >
              {label}
            </text>
          </g>
        );
      })}
      <circle cx={cx} cy={cy} r="34" fill="#13262D" />
      <text x={cx} y={cy + 4} textAnchor="middle" fontSize="13" fontWeight="600" fill="#FFFFFF">
        {firstName || "You"}
      </text>
    </svg>
  );
}

function OnboardingFlow({ mode = "signup", darkMode = false, onFinish, extraFooter = null }) {
  const navigate = useNavigate();
  const isSignup = mode === "signup";
  const scrollContainerRef = useRef(null);

  const [step, setStep] = useState(isSignup ? 0 : 1);
  const [maxStep, setMaxStep] = useState(isSignup ? 0 : 4);
  const [sub, setSub] = useState(-1); // -1 = consent screen, 0..5 = check-in sections
  const [checkInSkipped, setCheckInSkipped] = useState(false);

  const [account, setAccount] = useState({
    fullName: "",
    email: "",
    password: "",
    isAdultConfirmed: false,
  });
  const [about, setAbout] = useState({
    age: "",
    gender: "",
    profession: "",
    marital: "",
    education: "",
    location: "",
    schedule: "",
    typical_day: "",
  });
  const [consentGiven, setConsentGiven] = useState(false);
  const [shareWithClinician, setShareWithClinician] = useState(false);
  const [checkIn, setCheckIn] = useState({});
  const [prefs, setPrefs] = useState({
    primary_reason: "",
    focus_areas: [],
    style: "",
    mood_tracking: "",
    support_types: [],
  });

  const [activeUser, setActiveUser] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("user"));
    } catch {
      return null;
    }
  });
  const [serverGraph, setServerGraph] = useState({ nodes: [], edges: [] });
  const [statusMessage, setStatusMessage] = useState("");
  const [errorMessage, setErrorMessage] = useState("");
  const [saving, setSaving] = useState(false);
  const [progressSaved, setProgressSaved] = useState(false);

  const serifStyle = {
    fontFamily: '"Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif',
  };

  useEffect(() => {
    if (isSignup || !activeUser?.id) return;
    const loadExisting = async () => {
      try {
        const [profileResp, graphResp] = await Promise.all([
          API.get(`/onboarding/${activeUser.id}`),
          API.get(`/kb/${activeUser.id}/graph`),
        ]);
        const p = profileResp.data || {};
        const extra = p.onboarding_data || {};
        setAbout((prev) => ({
          ...prev,
          ...(extra.about_you || {}),
          age: p.age ?? extra.about_you?.age ?? "",
          profession: p.profession ?? extra.about_you?.profession ?? "",
          marital: p.relationship_status ?? extra.about_you?.marital ?? "",
        }));
        if (extra.check_in) setCheckIn(extra.check_in);
        if (extra.preferences) setPrefs((prev) => ({ ...prev, ...extra.preferences }));
        setConsentGiven(Boolean(p.consent_given));
        setShareWithClinician(Boolean(p.share_with_clinician));
        setCheckInSkipped(Boolean(p.check_in_skipped));
        setAccount((prev) => ({
          ...prev,
          fullName: activeUser.username || "",
          email: activeUser.email || "",
          isAdultConfirmed: Boolean(p.is_adult_confirmed || activeUser.is_adult_confirmed),
        }));
        setServerGraph(graphResp.data || { nodes: [], edges: [] });
      } catch (err) {
        console.log(err);
      }
    };
    loadExisting();
  }, [isSignup, activeUser?.id]);

  const firstName = useMemo(() => {
    const raw = (account.fullName || activeUser?.username || "").trim();
    return raw ? raw.split(/\s+/)[0] : "";
  }, [account.fullName, activeUser?.username]);

  const derivedNodes = useMemo(() => {
    if (serverGraph.nodes && serverGraph.nodes.length > 0) {
      return serverGraph.nodes
        .filter((n) => n.entity_type !== "user")
        .map((n) => ({
          label: n.label,
          category: CATEGORY_COLORS[n.entity_type] ? n.entity_type : "life_context",
        }));
    }
    return buildLocalNodes(about, checkIn, prefs);
  }, [serverGraph.nodes, about, checkIn, prefs]);

  const firstMessageText = useMemo(() => {
    const greeting = firstName ? `Hi ${firstName}.` : "Hi.";
    const topStressor = (checkIn.stress_sources || []).find((s) => s !== DECLINE);
    const topPattern = derivedNodes.find((n) => n.category === "pattern")?.label;
    let contextLine = "Thanks for sharing what feels comfortable right now.";
    if (topStressor && topPattern) {
      contextLine = `You mentioned ${topStressor.toLowerCase()} has been weighing on you, and ${topPattern.toLowerCase()} has been showing up lately.`;
    } else if (topStressor) {
      contextLine = `You mentioned ${topStressor.toLowerCase()} has been a major source of stress.`;
    } else if (topPattern) {
      contextLine = `It sounds like ${topPattern.toLowerCase()} has been showing up for you lately.`;
    }

    let styleLine = "We can talk it through or build a small plan, whichever feels right.";
    if (prefs.style === "Structured guidance") {
      styleLine = "If it helps, we can go step by step and build a small plan.";
    } else if (prefs.style === "Empathetic conversation") {
      styleLine = "We can simply talk first, at whatever pace feels right.";
    }
    return `${greeting} ${contextLine} ${styleLine}`;
  }, [firstName, checkIn.stress_sources, derivedNodes, prefs.style]);

  const goStep = (nextStep) => {
    setErrorMessage("");
    setStep(nextStep);
    setMaxStep((prev) => Math.max(prev, nextStep));
    if (nextStep >= 1) setProgressSaved(true);
    if (scrollContainerRef.current) {
      scrollContainerRef.current.scrollTo({ top: 0, behavior: "smooth" });
    }
    const mainContent = document.getElementById("main-content");
    if (mainContent) {
      mainContent.scrollTo({ top: 0, behavior: "smooth" });
    }
  };

  const handlePersistProfile = async (overrideConsent = consentGiven) => {
    const userId = activeUser?.id;
    if (!userId) {
      setErrorMessage("Please complete account creation first.");
      return false;
    }
    if (about.age !== "" && Number(about.age) < 18) {
      setErrorMessage(
        "MindBridge is available only to users aged 18 or older. Helpline: 1800-599-0019."
      );
      return false;
    }
    setSaving(true);
    setErrorMessage("");
    try {
      const payload = {
        age: about.age === "" ? null : Number(about.age),
        profession: isAnswered(about.profession) ? about.profession : null,
        interests: (checkIn.cope || []).filter((v) => v !== DECLINE).join(", ") || null,
        relationship_status: isAnswered(about.marital) ? about.marital : null,
        preferences: (prefs.support_types || []).filter((v) => v !== DECLINE).join(", ") || null,
        preferred_tone: STYLE_TO_TONE[prefs.style] || null,
        onboarding_data: {
          about_you: about,
          check_in: checkInSkipped ? {} : checkIn,
          preferences: prefs,
        },
        check_in_skipped: checkInSkipped,
        is_adult_confirmed: true,
        consent_given: Boolean(overrideConsent),
        share_with_clinician: Boolean(shareWithClinician),
      };
      const resp = await API.put(`/onboarding/${userId}`, payload);
      if (resp.data?.status === "partial_failure") {
        setErrorMessage(resp.data.message || "Update partially failed. Please retry.");
        return false;
      }
      const gResp = await API.get(`/kb/${userId}/graph`);
      setServerGraph(gResp.data || { nodes: [], edges: [] });
      setProgressSaved(true);
      setStatusMessage(
        overrideConsent
          ? "Profile saved."
          : "Consent turned off. Your saved answers were cleared."
      );
      setTimeout(() => setStatusMessage(""), 4500);
      return true;
    } catch (err) {
      setErrorMessage(err?.response?.data?.detail || "Could not save profile.");
      return false;
    } finally {
      setSaving(false);
    }
  };

  const handleContinue = async () => {
    setErrorMessage("");

    // Step 0: Account creation
    if (step === 0) {
      if (!account.fullName.trim()) {
        setErrorMessage("Enter your name.");
        return;
      }
      if (!/^\S+@\S+\.\S+$/.test(account.email.trim())) {
        setErrorMessage("Enter a valid email address.");
        return;
      }
      if (account.password.length < 8) {
        setErrorMessage("Use at least 8 characters.");
        return;
      }
      if (!account.isAdultConfirmed) {
        setErrorMessage(
          "MindBridge is available only to users aged 18 or older. Helpline: 1800-599-0019."
        );
        return;
      }

      if (activeUser?.id && localStorage.getItem("token")) {
        goStep(1);
        return;
      }

      setSaving(true);
      try {
        const resp = await API.post("/signup", {
          username: account.fullName.trim(),
          email: account.email.trim(),
          password: account.password,
          role: "patient",
          language: localStorage.getItem("language") || "en",
          is_adult_confirmed: true,
        });
        if (!resp.data?.user || !resp.data?.access_token) {
          setErrorMessage(resp.data?.message || "Could not create account.");
          return;
        }
        localStorage.setItem("token", resp.data.access_token);
        localStorage.setItem("user", JSON.stringify(resp.data.user));
        setActiveUser(resp.data.user);
        goStep(1);
      } catch (err) {
        setErrorMessage(err?.response?.data?.detail || "Could not create account.");
      } finally {
        setSaving(false);
      }
      return;
    }

    // Step 1: About you
    if (step === 1) {
      if (about.age !== "" && Number(about.age) < 18) {
        setErrorMessage(
          "MindBridge is available only to users aged 18 or older. No personal data was stored. Helpline: 1800-599-0019."
        );
        return;
      }
      setSub(consentGiven ? 0 : -1);
      goStep(2);
      return;
    }

    // Step 2: Check-in
    if (step === 2) {
      if (sub === -1) {
        if (!consentGiven) {
          setErrorMessage("Please confirm consent to continue, or skip the check-in for now.");
          return;
        }
        setCheckInSkipped(false);
        setSub(0);
        return;
      }
      if (sub < CHECK_IN_SECTIONS.length - 1) {
        setSub(sub + 1);
        return;
      }
      goStep(3);
      return;
    }

    // Step 3: Preferences -> save & show profile
    if (step === 3) {
      if (consentGiven) {
        const ok = await handlePersistProfile(true);
        if (!ok) return;
      } else {
        setServerGraph({ nodes: [], edges: [] });
      }
      goStep(4);
    }
  };

  const handleBack = () => {
    setErrorMessage("");
    if (step === 2 && sub > 0) {
      setSub(sub - 1);
      return;
    }
    if (step === 2 && sub === 0) {
      setSub(-1);
      return;
    }
    if (step > (isSignup ? 0 : 1)) {
      const prev = step - 1;
      setStep(prev);
      if (prev === 2 && !checkInSkipped) setSub(CHECK_IN_SECTIONS.length - 1);
    }
  };

  const handleExport = async () => {
    if (!activeUser?.id) return;
    try {
      const resp = await API.get(`/kb/${activeUser.id}/export`);
      const blob = new Blob([JSON.stringify(resp.data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `mindbridge_export_${activeUser.id}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setStatusMessage("Exported your data as JSON.");
    } catch {
      setErrorMessage("Failed to export data.");
    }
  };

  const handleWithdrawConsent = async () => {
    setConsentGiven(false);
    setShareWithClinician(false);
    await handlePersistProfile(false);
  };

  const handleDeleteProfile = async () => {
    if (!activeUser?.id) return;
    try {
      const resp = await API.delete(`/onboarding/${activeUser.id}`);
      if (resp.data?.status === "partial_failure") {
        setErrorMessage(resp.data.message || "Partial deletion failure. Retry.");
        return;
      }
      setAbout({
        age: "",
        gender: "",
        profession: "",
        marital: "",
        education: "",
        location: "",
        schedule: "",
        typical_day: "",
      });
      setCheckIn({});
      setPrefs({
        primary_reason: "",
        focus_areas: [],
        style: "",
        mood_tracking: "",
        support_types: [],
      });
      setConsentGiven(false);
      setShareWithClinician(false);
      setServerGraph({ nodes: [], edges: [] });
      setStatusMessage("Profile deleted.");
    } catch {
      setErrorMessage("Failed to delete onboarding profile.");
    }
  };

  const inputCls = `w-full rounded-xl px-3.5 py-2.5 text-sm border outline-none focus:ring-2 focus:ring-[#7FB7BD] ${
    darkMode
      ? "bg-[#0f172a] border-gray-600 text-white placeholder-gray-400"
      : "bg-white border-[#CBD6DA] text-[#13262D] placeholder-[#5A6E76]"
  }`;

  const aboutAnswered = countAnswered(about, [
    "age",
    "gender",
    "profession",
    "marital",
    "education",
    "location",
    "schedule",
    "typical_day",
  ]);
  const allCheckInKeys = CHECK_IN_SECTIONS.flatMap((s) => s.questions.map((q) => q.key));
  const checkInAnswered = countAnswered(checkIn, allCheckInKeys);
  const prefsAnswered = countAnswered(prefs, [
    "primary_reason",
    "focus_areas",
    "style",
    "mood_tracking",
    "support_types",
  ]);

  const primaryLabel =
    step === 2 && sub === CHECK_IN_SECTIONS.length - 1
      ? "Finish check-in"
      : step === 3
        ? "Create my profile"
        : saving
          ? "Saving..."
          : "Continue";

  const continueDisabled =
    saving || (step === 2 && sub === -1 && !consentGiven);

  return (
    <div
      ref={scrollContainerRef}
      className={`${
        isSignup ? "h-screen overflow-y-auto" : "min-h-full"
      } w-full py-6 px-4 pb-12 ${
        darkMode ? "bg-[#0f172a] text-gray-100" : "bg-[#EBF0F2] text-[#13262D]"
      }`}
    >
      <div className="mx-auto w-full max-w-[480px]">
        {/* Header */}
        <div className="flex items-center justify-between mb-5">
          <BrandLogo darkMode={darkMode} size="md" />
          {progressSaved && (
            <span role="status" className="text-xs font-medium text-[#2D6658]">
              ✓ Saved
            </span>
          )}
        </div>

        {/* 5-step progress stepper */}
        <nav aria-label="Onboarding progress" className="mb-5">
          <div className="flex items-center">
            {STEP_NAMES.map((name, i) => {
              const completed = i < step;
              const current = i === step;
              const reachable = i <= maxStep && !(i === 0 && !isSignup);
              return (
                <div key={name} className={`flex items-center ${i < STEP_NAMES.length - 1 ? "flex-1" : ""}`}>
                  <button
                    type="button"
                    disabled={!reachable}
                    onClick={() => reachable && goStep(i)}
                    aria-label={name}
                    className={`w-7 h-7 rounded-full flex items-center justify-center text-xs font-semibold shrink-0 transition focus:outline-none focus:ring-2 focus:ring-[#7FB7BD] ${
                      completed
                        ? "bg-[#2B7A83] text-white"
                        : current
                          ? darkMode
                            ? "border-2 border-[#7FB7BD] bg-[#1e293b] text-white"
                            : "border-2 border-[#13262D] bg-white text-[#13262D] shadow-[0_0_0_4px_rgba(19,38,45,0.12)]"
                          : darkMode
                            ? "border border-gray-600 bg-[#1e293b] text-gray-500"
                            : "border border-[#CBD6DA] bg-white text-[#5A6E76]"
                    } ${reachable ? "cursor-pointer" : "cursor-not-allowed opacity-70"}`}
                  >
                    {completed ? "✓" : i + 1}
                  </button>
                  {i < STEP_NAMES.length - 1 && (
                    <div
                      className={`h-[2px] flex-1 mx-1 ${
                        i < step ? "bg-[#2B7A83]" : darkMode ? "bg-gray-700" : "bg-[#CBD6DA]"
                      }`}
                    />
                  )}
                </div>
              );
            })}
          </div>
          <p className={`text-xs mt-2 ${darkMode ? "text-gray-400" : "text-[#5A6E76]"}`}>
            Step {step + 1} of 5: {STEP_NAMES[step]}
          </p>
        </nav>

        {/* Main Card */}
        <div
          className={`rounded-2xl border p-5 sm:p-6 shadow-sm ${
            darkMode ? "bg-[#1e293b] border-gray-700" : "bg-[#F9FBFB] border-[#CBD6DA]"
          }`}
        >
          {statusMessage && (
            <div className="mb-4 rounded-xl px-4 py-3 text-sm bg-[#E3EFF0] text-[#13262D]">
              {statusMessage}
            </div>
          )}
          {errorMessage && (
            <div className="mb-4 rounded-xl px-4 py-3 text-sm bg-[#F9E8E6] text-[#A33A2B] border border-[#E5BDB7]">
              {errorMessage}
            </div>
          )}

          {/* STEP 0: ACCOUNT */}
          {step === 0 && (
            <div className="flex flex-col gap-4">
              <div>
                <h1 className="text-[27px] font-semibold leading-tight" style={serifStyle}>
                  Create your account
                </h1>
                <p className={`text-sm mt-1 ${darkMode ? "text-gray-300" : "text-[#5A6E76]"}`}>
                  A few details so we can keep your space private and yours.
                </p>
              </div>
              <div>
                <label className="block text-sm font-medium mb-1">Full name</label>
                <input
                  type="text"
                  autoComplete="name"
                  value={account.fullName}
                  onChange={(e) => setAccount({ ...account, fullName: e.target.value })}
                  className={inputCls}
                />
              </div>
              <div>
                <label className="block text-sm font-medium mb-1">Email</label>
                <input
                  type="email"
                  autoComplete="email"
                  value={account.email}
                  onChange={(e) => setAccount({ ...account, email: e.target.value })}
                  className={inputCls}
                />
              </div>
              <div>
                <label className="block text-sm font-medium mb-1">Password</label>
                <input
                  type="password"
                  autoComplete="new-password"
                  value={account.password}
                  onChange={(e) => setAccount({ ...account, password: e.target.value })}
                  className={inputCls}
                />
              </div>
              <label className="flex items-start gap-2.5 text-sm pt-1">
                <input
                  type="checkbox"
                  checked={account.isAdultConfirmed}
                  onChange={(e) =>
                    setAccount({ ...account, isAdultConfirmed: e.target.checked })
                  }
                  className="mt-1"
                />
                <span>I confirm that I am 18 years or older.</span>
              </label>
            </div>
          )}

          {/* STEP 1: ABOUT YOU */}
          {step === 1 && (
            <div className="flex flex-col gap-4">
              <div>
                <h1 className="text-[27px] font-semibold leading-tight" style={serifStyle}>
                  A little about your life
                </h1>
                <p className={`text-sm mt-1 ${darkMode ? "text-gray-300" : "text-[#5A6E76]"}`}>
                  This helps MindBridge understand your circumstances. Skip anything you would rather not share.
                </p>
              </div>

              <div>
                <label className="block text-sm font-medium mb-1">Age (optional, 18+)</label>
                <input
                  type="number"
                  min="18"
                  max="120"
                  value={about.age}
                  onChange={(e) => setAbout({ ...about, age: e.target.value })}
                  className={inputCls}
                />
              </div>

              <div>
                <label className="block text-sm font-medium mb-1">Gender (optional)</label>
                <select
                  value={about.gender}
                  onChange={(e) => setAbout({ ...about, gender: e.target.value })}
                  className={inputCls}
                >
                  <option value="">Select</option>
                  {["Woman", "Man", "Non-binary", "Self-describe", DECLINE].map((o) => (
                    <option key={o} value={o}>{o}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-sm font-medium mb-1">Profession (optional)</label>
                <select
                  value={about.profession}
                  onChange={(e) => setAbout({ ...about, profession: e.target.value })}
                  className={inputCls}
                >
                  <option value="">Select</option>
                  {["Student", "Employed", "Self-employed", "Unemployed", "Homemaker", "Retired", DECLINE].map((o) => (
                    <option key={o} value={o}>{o}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-sm font-medium mb-2">Marital status (optional)</label>
                <ChipGroup
                  options={["Single", "Married", "Divorced", "Widowed"]}
                  value={about.marital}
                  onChange={(v) => setAbout({ ...about, marital: v })}
                  darkMode={darkMode}
                />
              </div>

              <div>
                <label className="block text-sm font-medium mb-1">Highest education (optional)</label>
                <select
                  value={about.education}
                  onChange={(e) => setAbout({ ...about, education: e.target.value })}
                  className={inputCls}
                >
                  <option value="">Select</option>
                  {["High school", "Diploma", "Bachelor's degree", "Master's degree", "Doctorate", "Other", DECLINE].map((o) => (
                    <option key={o} value={o}>{o}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-sm font-medium mb-1">Location (optional)</label>
                <input
                  type="text"
                  placeholder="City or country"
                  value={about.location}
                  onChange={(e) => setAbout({ ...about, location: e.target.value })}
                  className={inputCls}
                />
              </div>

              <div>
                <label className="block text-sm font-medium mb-1">Work or study schedule (optional)</label>
                <select
                  value={about.schedule}
                  onChange={(e) => setAbout({ ...about, schedule: e.target.value })}
                  className={inputCls}
                >
                  <option value="">Select</option>
                  {["Regular daytime", "Shift work", "Flexible or remote", "Class-based", "Irregular", "Not working", DECLINE].map((o) => (
                    <option key={o} value={o}>{o}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-sm font-medium mb-1">Describe a typical day (optional)</label>
                <textarea
                  rows={3}
                  placeholder="Wake-up time, work or classes, evenings…"
                  value={about.typical_day}
                  onChange={(e) => setAbout({ ...about, typical_day: e.target.value })}
                  className={inputCls}
                />
              </div>
            </div>
          )}

          {/* STEP 2: CHECK-IN (Consent + 6 sections) */}
          {step === 2 && sub === -1 && (
            <div className="flex flex-col gap-4">
              <div>
                <h1 className="text-[27px] font-semibold leading-tight" style={serifStyle}>
                  Before the check-in
                </h1>
                <p className={`text-sm mt-1 ${darkMode ? "text-gray-300" : "text-[#5A6E76]"}`}>
                  The next questions are about your emotions, sleep, relationships and history.
                </p>
              </div>

              <ul className={`text-sm space-y-2 list-disc pl-5 ${darkMode ? "text-gray-200" : "text-[#13262D]"}`}>
                <li>We ask so MindBridge can give you more relevant support.</li>
                <li>Your answers are not a diagnosis.</li>
                <li>Every question is optional — edit or delete anytime.</li>
                <li>Your answers stay private unless you choose to share with a clinician.</li>
              </ul>

              <label className="flex items-start gap-2.5 text-sm pt-2">
                <input
                  type="checkbox"
                  checked={consentGiven}
                  onChange={(e) => setConsentGiven(e.target.checked)}
                  className="mt-1"
                />
                <span>
                  I agree to save my answers so MindBridge can personalize my chats.
                </span>
              </label>

              <button
                type="button"
                onClick={() => {
                  setCheckInSkipped(true);
                  goStep(3);
                }}
                className={`text-left text-sm underline pt-1 ${
                  darkMode ? "text-gray-300" : "text-[#5A6E76]"
                }`}
              >
                Skip the check-in for now
              </button>
            </div>
          )}

          {step === 2 && sub >= 0 && (
            <div className="flex flex-col gap-5">
              <div>
                <div className="flex gap-1.5 mb-2">
                  {CHECK_IN_SECTIONS.map((s, idx) => (
                    <div
                      key={s.title}
                      className={`h-1.5 flex-1 rounded-full ${
                        idx <= sub ? "bg-[#2B7A83]" : darkMode ? "bg-gray-700" : "bg-[#CBD6DA]"
                      }`}
                    />
                  ))}
                </div>
                <p className={`text-xs mb-1 ${darkMode ? "text-gray-400" : "text-[#5A6E76]"}`}>
                  Section {sub + 1} of {CHECK_IN_SECTIONS.length}
                </p>
                <h1 className="text-[25px] font-semibold leading-tight" style={serifStyle}>
                  {CHECK_IN_SECTIONS[sub].title}
                </h1>
                <p className={`text-sm mt-1 ${darkMode ? "text-gray-300" : "text-[#5A6E76]"}`}>
                  {CHECK_IN_SECTIONS[sub].subtitle}
                </p>
              </div>

              {CHECK_IN_SECTIONS[sub].questions.map((q) => (
                <div key={q.key}>
                  <label className="block text-sm font-medium mb-2">{q.label}</label>
                  {q.type === "textarea" ? (
                    <textarea
                      rows={3}
                      placeholder={q.placeholder}
                      value={checkIn[q.key] || ""}
                      onChange={(e) => setCheckIn({ ...checkIn, [q.key]: e.target.value })}
                      className={inputCls}
                    />
                  ) : (
                    <ChipGroup
                      options={q.options}
                      value={checkIn[q.key]}
                      multi={Boolean(q.multi)}
                      onChange={(val) => setCheckIn({ ...checkIn, [q.key]: val })}
                      darkMode={darkMode}
                    />
                  )}
                </div>
              ))}

              {CHECK_IN_SECTIONS[sub].safetyNotice && (
                <div className="rounded-xl p-3.5 text-sm bg-[#F6ECD6] text-[#5C4513]">
                  If you are in crisis or thinking about harming yourself, contact your local emergency number or a crisis line now (1800-599-0019). MindBridge is not an emergency service.
                </div>
              )}
            </div>
          )}

          {/* STEP 3: PREFERENCES */}
          {step === 3 && (
            <div className="flex flex-col gap-5">
              <div>
                <h1 className="text-[27px] font-semibold leading-tight" style={serifStyle}>
                  How should MindBridge support you?
                </h1>
                <p className={`text-sm mt-1 ${darkMode ? "text-gray-300" : "text-[#5A6E76]"}`}>
                  You can change any of this later in Settings.
                </p>
              </div>

              <div>
                <label className="block text-sm font-medium mb-2">
                  What is your primary reason for using MindBridge?
                </label>
                <ChipGroup
                  options={[
                    "Talk through feelings",
                    "Manage stress",
                    "Build healthier habits",
                    "Track my mood",
                    "Just exploring",
                  ]}
                  value={prefs.primary_reason}
                  onChange={(v) => setPrefs({ ...prefs, primary_reason: v })}
                  darkMode={darkMode}
                />
              </div>

              <div>
                <label className="block text-sm font-medium mb-2">
                  What areas would you like to work on?
                </label>
                <ChipGroup
                  multi
                  options={[
                    "Stress",
                    "Anxiety",
                    "Sleep",
                    "Focus",
                    "Self-esteem",
                    "Relationships",
                    "Motivation",
                  ]}
                  value={prefs.focus_areas}
                  onChange={(v) => setPrefs({ ...prefs, focus_areas: v })}
                  darkMode={darkMode}
                />
              </div>

              <div>
                <label className="block text-sm font-medium mb-2">
                  Do you prefer empathetic conversation or structured guidance?
                </label>
                <ChipGroup
                  options={["Empathetic conversation", "Structured guidance", "A mix of both"]}
                  value={prefs.style}
                  onChange={(v) => setPrefs({ ...prefs, style: v })}
                  darkMode={darkMode}
                />
              </div>

              <div>
                <label className="block text-sm font-medium mb-2">
                  Would you like to track your mood regularly?
                </label>
                <ChipGroup
                  options={["Daily", "A few times a week", "Weekly", "Not now"]}
                  value={prefs.mood_tracking}
                  onChange={(v) => setPrefs({ ...prefs, mood_tracking: v })}
                  darkMode={darkMode}
                />
              </div>

              <div>
                <label className="block text-sm font-medium mb-2">
                  What kind of support do you find most helpful?
                </label>
                <ChipGroup
                  multi
                  options={[
                    "Being listened to",
                    "Coping exercises",
                    "Journaling prompts",
                    "Gentle reminders",
                    "Learning how the mind works",
                  ]}
                  value={prefs.support_types}
                  onChange={(v) => setPrefs({ ...prefs, support_types: v })}
                  darkMode={darkMode}
                />
              </div>

              <label className="flex items-start gap-2.5 text-sm pt-2 border-t border-[#CBD6DA]/60">
                <input
                  type="checkbox"
                  checked={consentGiven}
                  onChange={(e) => setConsentGiven(e.target.checked)}
                  className="mt-1"
                />
                <span>
                  Save these answers to personalize my chats.
                </span>
              </label>

              <label className="flex items-start gap-2.5 text-sm">
                <input
                  type="checkbox"
                  checked={shareWithClinician}
                  onChange={(e) => setShareWithClinician(e.target.checked)}
                  className="mt-1"
                />
                <span>
                  Share my profile with my clinician.
                </span>
              </label>
            </div>
          )}

          {/* STEP 4: YOUR PROFILE */}
          {step === 4 && (
            <div className="flex flex-col gap-5">
              <div>
                <h1 className="text-[27px] font-semibold leading-tight" style={serifStyle}>
                  {firstName ? `${firstName}, your profile is ready` : "Your profile is ready"}
                </h1>
                <p className={`text-sm mt-1 ${darkMode ? "text-gray-300" : "text-[#5A6E76]"}`}>
                  This is the starting context MindBridge will use. It updates as you talk and journal.
                </p>
              </div>

              <div>
                <h2 className="text-[19px] font-semibold mb-2" style={serifStyle}>
                  Your snapshot
                </h2>
                <RadialMemoryGraph firstName={firstName} nodes={derivedNodes} darkMode={darkMode} />
                <div className="flex flex-wrap gap-x-4 gap-y-1.5 mt-2 text-xs">
                  {CATEGORY_LABELS.map((cat) => (
                    <span key={cat.key} className="flex items-center gap-1.5">
                      <span
                        className="inline-block w-2.5 h-2.5 rounded-full"
                        style={{ backgroundColor: CATEGORY_COLORS[cat.key] }}
                      />
                      {cat.label}
                    </span>
                  ))}
                </div>
                <p className={`text-xs mt-2 ${darkMode ? "text-gray-400" : "text-[#5A6E76]"}`}>
                  Not a diagnosis. You can change or remove anything anytime.
                </p>
              </div>

              <div>
                <h2 className="text-[19px] font-semibold mb-2" style={serifStyle}>
                  Your first message
                </h2>
                <div className="rounded-2xl p-4 text-sm leading-relaxed bg-[#E3EFF0] text-[#13262D]">
                  {firstMessageText}
                </div>
              </div>

              <div>
                <h2 className="text-[19px] font-semibold mb-2" style={serifStyle}>
                  What you shared
                </h2>
                <div className="divide-y divide-[#CBD6DA]/60 text-sm">
                  <div className="py-2.5 flex justify-between items-center">
                    <span>About you — {aboutAnswered} of 8 answered</span>
                    <button type="button" onClick={() => goStep(1)} className="text-[#2B7A83] font-medium hover:underline">
                      Edit
                    </button>
                  </div>
                  <div className="py-2.5 flex justify-between items-center">
                    <span>
                      Check-in —{" "}
                      {checkInSkipped ? "Skipped" : `${checkInAnswered} of ${allCheckInKeys.length} answered`}
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        setSub(consentGiven ? 0 : -1);
                        goStep(2);
                      }}
                      className="text-[#2B7A83] font-medium hover:underline"
                    >
                      {checkInSkipped ? "Complete" : "Edit"}
                    </button>
                  </div>
                  <div className="py-2.5 flex justify-between items-center">
                    <span>Preferences — {prefsAnswered} of 5 answered</span>
                    <button type="button" onClick={() => goStep(3)} className="text-[#2B7A83] font-medium hover:underline">
                      Edit
                    </button>
                  </div>
                </div>
              </div>

              <details className={`rounded-xl border p-3.5 text-sm ${darkMode ? "border-gray-700" : "border-[#CBD6DA]"}`}>
                <summary className="font-medium cursor-pointer">How this is used</summary>
                <ol className="list-decimal pl-5 mt-2 space-y-1.5 text-xs leading-relaxed">
                  <li>Your answers are only saved with your consent.</li>
                  <li>They help MindBridge remember what matters to you.</li>
                  <li>Replies are tailored to your tone and needs.</li>
                  <li>You can edit, download, or delete your data anytime.</li>
                </ol>
              </details>

              <div className="rounded-xl p-4 text-sm bg-[#ECE9F6] text-[#13262D]">
                Optional check-in scales (PHQ-9 / GAD-7) are available later with your separate consent.
              </div>

              <button
                type="button"
                onClick={() => {
                  if (onFinish) {
                    onFinish();
                  } else if (isSignup) {
                    window.location.href = "/";
                  } else {
                    navigate("/");
                  }
                }}
                className="w-full py-3 rounded-xl font-medium text-white bg-[#13262D] hover:opacity-90 transition cursor-pointer"
              >
                Start my first conversation
              </button>

              {activeUser?.id && (
                <div className="flex flex-wrap gap-2 justify-between pt-2 border-t border-[#CBD6DA]/60">
                  <button
                    type="button"
                    onClick={handleExport}
                    className="px-3.5 py-2 rounded-xl text-xs font-medium border border-[#CBD6DA] hover:border-[#2B7A83]"
                  >
                    Download data
                  </button>
                  <button
                    type="button"
                    onClick={handleWithdrawConsent}
                    className="px-3.5 py-2 rounded-xl text-xs font-medium border border-[#B8801F] text-[#B8801F]"
                  >
                    Withdraw consent
                  </button>
                  <button
                    type="button"
                    onClick={handleDeleteProfile}
                    className="px-3.5 py-2 rounded-xl text-xs font-medium border border-[#A33A2B] text-[#A33A2B]"
                  >
                    Delete profile
                  </button>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Sticky bottom navigation bar */}
        {step < 4 && (
          <div
            className={`sticky bottom-0 py-4 mt-2 flex items-center justify-between gap-3 ${
              darkMode ? "bg-gradient-to-t from-[#0f172a] via-[#0f172a]/95 to-transparent" : "bg-gradient-to-t from-[#EBF0F2] via-[#EBF0F2]/95 to-transparent"
            }`}
          >
            <button
              type="button"
              disabled={step === (isSignup ? 0 : 1) && sub <= -1}
              onClick={handleBack}
              className={`px-5 py-3 rounded-xl text-sm font-medium border transition ${
                darkMode
                  ? "border-gray-600 text-gray-200 disabled:opacity-40"
                  : "border-[#CBD6DA] text-[#13262D] bg-transparent disabled:opacity-40"
              }`}
            >
              Back
            </button>
            <button
              type="button"
              disabled={continueDisabled}
              onClick={handleContinue}
              className="flex-1 py-3 rounded-xl text-sm font-medium text-white bg-[#13262D] hover:opacity-90 disabled:opacity-40 transition cursor-pointer"
            >
              {primaryLabel}
            </button>
          </div>
        )}

        {extraFooter}
      </div>
    </div>
  );
}

export default OnboardingFlow;
