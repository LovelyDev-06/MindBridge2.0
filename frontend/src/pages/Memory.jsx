import { useEffect, useState } from "react";
import API from "../api/api";

const SOURCE_LABELS = {
  chat: "Chat",
  journal: "Journal",
  mood: "Mood check-in",
  user_edit: "Edited by you",
  conversation_summary: "Chat summary",
};

const TYPE_LABELS = {
  conversation_fact: "Personal detail",
  significant_event: "Life event",
  recurring_concern: "Recurring topic",
  mood_pattern: "Mood trend",
  journal_memory: "Journal note",
  conversation_summary: "Chat summary",
};

function formatDate(value) {
  if (!value) return "";
  try {
    return new Date(value).toLocaleDateString(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
    });
  } catch {
    return "";
  }
}

function Memory({ darkMode }) {
  const user = JSON.parse(localStorage.getItem("user"));
  const [tab, setTab] = useState("active");
  const [memoryEnabled, setMemoryEnabled] = useState(true);
  const [memories, setMemories] = useState([]);
  const [summaries, setSummaries] = useState([]);
  const [loading, setLoading] = useState(true);
  const [toggling, setToggling] = useState(false);
  const [message, setMessage] = useState("");
  const [editingId, setEditingId] = useState(null);
  const [editText, setEditText] = useState("");
  const [confirmClearAll, setConfirmClearAll] = useState(false);

  const showMessage = (text) => {
    setMessage(text);
    setTimeout(() => setMessage(""), 4000);
  };

  const fetchMemories = async (includeHistory = tab === "history") => {
    try {
      setLoading(true);
      const resp = await API.get(
        `/memory/${user.id}?include_history=${includeHistory ? "true" : "false"}`,
      );
      setMemoryEnabled(Boolean(resp.data?.memory_enabled ?? true));
      setMemories(resp.data?.memories || []);
      setSummaries(resp.data?.summaries || []);
    } catch (error) {
      console.log(error);
      showMessage("Could not load your memories.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchMemories(tab === "history");
  }, [tab]);

  const handleToggleMemory = async () => {
    const next = !memoryEnabled;
    setToggling(true);
    try {
      const resp = await API.put(`/memory/${user.id}/settings`, {
        memory_enabled: next,
      });
      setMemoryEnabled(Boolean(resp.data?.memory_enabled));
      showMessage(
        next
          ? "Memory is turned on. New helpful context can be saved."
          : "Memory is paused. MindBridge won't save or use memories in chat.",
      );
    } catch (error) {
      console.log(error);
      showMessage("Could not update your memory preference.");
    } finally {
      setToggling(false);
    }
  };

  const startEdit = (item) => {
    setEditingId(item.id);
    setEditText(item.content || "");
  };

  const cancelEdit = () => {
    setEditingId(null);
    setEditText("");
  };

  const saveEdit = async (itemId) => {
    const trimmed = editText.trim();
    if (!trimmed) {
      showMessage("Please enter updated text before saving.");
      return;
    }
    try {
      await API.patch(`/memory/${itemId}`, { content: trimmed });
      setEditingId(null);
      setEditText("");
      showMessage("Updated. The previous version stays in History.");
      await fetchMemories(tab === "history");
    } catch (error) {
      console.log(error);
      showMessage(error?.response?.data?.detail || "Could not update memory.");
    }
  };

  const deleteMemory = async (itemId) => {
    try {
      const resp = await API.delete(`/memory/item/${itemId}`);
      if (resp.data?.status === "partial_failure") {
        showMessage(
          resp.data.message || "Could not finish deleting. Please try again.",
        );
      } else {
        showMessage("Memory removed.");
      }
      await fetchMemories(tab === "history");
    } catch (error) {
      console.log(error);
      showMessage("Could not delete memory.");
    }
  };

  const deleteSummary = async (summaryId) => {
    try {
      const resp = await API.delete(`/memory/summary/${summaryId}`);
      if (resp.data?.status === "partial_failure") {
        showMessage(
          resp.data.message || "Could not finish deleting. Please try again.",
        );
      } else {
        showMessage("Chat summary removed.");
      }
      await fetchMemories(tab === "history");
    } catch (error) {
      console.log(error);
      showMessage("Could not delete chat summary.");
    }
  };

  const deleteAll = async () => {
    try {
      const resp = await API.delete(`/memory/${user.id}`);
      if (resp.data?.status === "partial_failure") {
        showMessage(
          resp.data.message || "Some items could not be removed. Please retry.",
        );
      } else {
        showMessage("All saved memories and summaries were deleted.");
        setConfirmClearAll(false);
      }
      await fetchMemories(tab === "history");
    } catch (error) {
      console.log(error);
      showMessage("Could not clear memories.");
    }
  };

  const cardBg = darkMode
    ? "bg-[#1e293b] border-gray-700 text-gray-100"
    : "bg-white border-gray-200 text-gray-800";

  const mutedText = darkMode ? "text-gray-400" : "text-gray-500";

  const tabButton = (key, label, count) => {
    const active = tab === key;
    return (
      <button
        onClick={() => setTab(key)}
        className={`px-4 py-2 rounded-xl text-sm font-medium transition ${
          active
            ? "bg-[#4a8776] text-white"
            : darkMode
              ? "bg-[#1e293b] text-gray-300 hover:bg-[#2D6658]/30"
              : "bg-white text-gray-700 hover:bg-[#DCEFE9]"
        }`}
      >
        {label}
        {typeof count === "number" ? ` (${count})` : ""}
      </button>
    );
  };

  return (
    <div className="max-w-4xl mx-auto px-4 py-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mb-6">
        <div>
          <h1
            className={`text-2xl font-bold ${
              darkMode ? "text-white" : "text-gray-900"
            }`}
          >
            My Memory
          </h1>
          <p className={`text-sm mt-1 ${mutedText}`}>
            See, edit, pause, or remove what MindBridge remembers to support you.
          </p>
        </div>

        <button
          onClick={handleToggleMemory}
          disabled={toggling}
          className={`px-4 py-2.5 rounded-xl text-sm font-medium transition shrink-0 ${
            memoryEnabled
              ? "bg-[#DCEFE9] text-[#1E4A3F] hover:bg-[#cbe5dd]"
              : darkMode
                ? "bg-gray-700 text-gray-200 hover:bg-gray-600"
                : "bg-gray-200 text-gray-700 hover:bg-gray-300"
          }`}
        >
          {memoryEnabled ? "Memory: On" : "Memory: Paused"}
        </button>
      </div>

      {message && (
        <div
          className={`mb-5 px-4 py-3 rounded-xl text-sm border ${
            darkMode
              ? "bg-[#1e293b] border-[#4a8776] text-[#a7dcd0]"
              : "bg-[#DCEFE9] border-[#4a8776]/40 text-[#1E4A3F]"
          }`}
        >
          {message}
        </div>
      )}

      {!memoryEnabled && (
        <div
          className={`mb-5 px-4 py-3 rounded-xl text-sm border ${
            darkMode
              ? "bg-amber-900/20 border-amber-600/50 text-amber-200"
              : "bg-amber-50 border-amber-200 text-amber-800"
          }`}
        >
          Memory is currently paused. Existing items stay here until you remove
          them, and none are used in chat.
        </div>
      )}

      {/* Tabs + Delete all */}
      <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
        <div className="flex flex-wrap gap-2">
          {tabButton("active", "Active")}
          {tabButton("history", "History")}
          {tabButton("summaries", "Chat summaries", summaries.length)}
        </div>

        {!confirmClearAll ? (
          <button
            onClick={() => setConfirmClearAll(true)}
            className={`text-sm font-medium px-3.5 py-2 rounded-xl border transition ${
              darkMode
                ? "border-red-500/40 text-red-400 hover:bg-red-500/10"
                : "border-red-200 text-red-600 hover:bg-red-50"
            }`}
          >
            Delete all
          </button>
        ) : (
          <div className="flex items-center gap-2">
            <span className={`text-xs ${mutedText}`}>Remove everything?</span>
            <button
              onClick={deleteAll}
              className="text-xs font-medium px-3 py-1.5 rounded-lg bg-red-600 text-white hover:bg-red-700"
            >
              Confirm
            </button>
            <button
              onClick={() => setConfirmClearAll(false)}
              className={`text-xs font-medium px-3 py-1.5 rounded-lg border ${
                darkMode
                  ? "border-gray-600 text-gray-300"
                  : "border-gray-300 text-gray-600"
              }`}
            >
              Cancel
            </button>
          </div>
        )}
      </div>

      {/* Content */}
      {loading ? (
        <div className={`text-sm py-12 text-center ${mutedText}`}>
          Loading your memories...
        </div>
      ) : tab === "summaries" ? (
        summaries.length === 0 ? (
          <div className={`rounded-2xl border p-8 text-center ${cardBg}`}>
            <p className={`text-sm ${mutedText}`}>
              No chat summaries saved yet.
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {summaries.map((s) => (
              <div key={s.id} className={`rounded-2xl border p-5 ${cardBg}`}>
                <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`text-xs font-medium px-2.5 py-0.5 rounded-full ${
                        darkMode
                          ? "bg-amber-900/40 text-amber-200"
                          : "bg-amber-100 text-amber-800"
                      }`}
                    >
                      Inferred
                    </span>
                    <span className={`text-xs ${mutedText}`}>
                      Chat summary
                    </span>
                    {s.updated_at && (
                      <span className={`text-xs ${mutedText}`}>
                        • {formatDate(s.updated_at)}
                      </span>
                    )}
                  </div>
                  <button
                    onClick={() => deleteSummary(s.id)}
                    className={`text-xs font-medium px-3 py-1.5 rounded-lg transition ${
                      darkMode
                        ? "text-red-400 hover:bg-red-500/10"
                        : "text-red-600 hover:bg-red-50"
                    }`}
                  >
                    Delete
                  </button>
                </div>
                <p className="text-sm leading-relaxed">{s.summary_text}</p>
              </div>
            ))}
          </div>
        )
      ) : memories.length === 0 ? (
        <div className={`rounded-2xl border p-8 text-center ${cardBg}`}>
          <p className={`text-sm ${mutedText}`}>
            {tab === "history"
              ? "No memory history yet."
              : "No active memories yet. Helpful details from your chats, journals, and mood check-ins will appear here."}
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {memories.map((item) => {
            const isEditing = editingId === item.id;
            const isSuperseded = item.status === "superseded";
            return (
              <div
                key={item.id}
                className={`rounded-2xl border p-5 transition ${cardBg} ${
                  isSuperseded ? "opacity-75" : ""
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`text-xs font-medium px-2.5 py-0.5 rounded-full ${
                        item.is_inferred
                          ? darkMode
                            ? "bg-amber-900/40 text-amber-200"
                            : "bg-amber-100 text-amber-800"
                          : darkMode
                            ? "bg-emerald-900/40 text-emerald-200"
                            : "bg-emerald-100 text-emerald-800"
                      }`}
                    >
                      {item.is_inferred ? "Inferred" : "Stated"}
                    </span>

                    {isSuperseded && (
                      <span
                        className={`text-xs font-medium px-2.5 py-0.5 rounded-full ${
                          darkMode
                            ? "bg-gray-700 text-gray-300"
                            : "bg-gray-100 text-gray-600"
                        }`}
                      >
                        Replaced
                      </span>
                    )}

                    <span className={`text-xs ${mutedText}`}>
                      {TYPE_LABELS[item.memory_type] || "Memory"} •{" "}
                      {SOURCE_LABELS[item.source] || "Saved"}
                    </span>

                    {item.event_at && (
                      <span className={`text-xs ${mutedText}`}>
                        • {formatDate(item.event_at)}
                      </span>
                    )}
                  </div>

                  {!isEditing && (
                    <div className="flex items-center gap-1">
                      {!isSuperseded && (
                        <button
                          onClick={() => startEdit(item)}
                          className={`text-xs font-medium px-3 py-1.5 rounded-lg transition ${
                            darkMode
                              ? "text-[#7AB8A8] hover:bg-[#2D6658]/20"
                              : "text-[#2D6658] hover:bg-[#DCEFE9]"
                          }`}
                        >
                          Edit
                        </button>
                      )}
                      <button
                        onClick={() => deleteMemory(item.id)}
                        className={`text-xs font-medium px-3 py-1.5 rounded-lg transition ${
                          darkMode
                            ? "text-red-400 hover:bg-red-500/10"
                            : "text-red-600 hover:bg-red-50"
                        }`}
                      >
                        Delete
                      </button>
                    </div>
                  )}
                </div>

                {isEditing ? (
                  <div className="space-y-3">
                    <textarea
                      value={editText}
                      onChange={(e) => setEditText(e.target.value)}
                      rows={3}
                      className={`w-full rounded-xl border px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-[#4a8776]/40 ${
                        darkMode
                          ? "bg-[#0f172a] border-gray-600 text-white"
                          : "bg-gray-50 border-gray-300 text-gray-900"
                      }`}
                    />
                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => saveEdit(item.id)}
                        className="px-4 py-1.5 rounded-lg text-xs font-medium bg-[#4a8776] text-white hover:bg-[#2D6658]"
                      >
                        Save
                      </button>
                      <button
                        onClick={cancelEdit}
                        className={`px-4 py-1.5 rounded-lg text-xs font-medium border ${
                          darkMode
                            ? "border-gray-600 text-gray-300"
                            : "border-gray-300 text-gray-600"
                        }`}
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : (
                  <p className="text-sm leading-relaxed">{item.content}</p>
                )}

                {tab === "history" && isSuperseded && (
                  <p className={`text-xs mt-2 ${mutedText}`}>
                    Replaced by a newer update.
                  </p>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export default Memory;
