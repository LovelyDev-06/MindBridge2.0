import { useEffect, useState } from "react";
import API from "../api/api";

const SOURCE_LABELS = {
  upload: "Uploaded file",
  journal: "Journal",
  onboarding: "Profile",
};

const STATUS_LABELS = {
  indexed: "Ready for chat",
  pending_consent: "Private (not used in chat)",
  failed: "Could not process",
};

function PersonalKB({ darkMode }) {
  const user = JSON.parse(localStorage.getItem("user"));
  const [docs, setDocs] = useState([]);
  const [consentGiven, setConsentGiven] = useState(false);
  const [message, setMessage] = useState("");
  const [uploading, setUploading] = useState(false);

  const showMessage = (text) => {
    setMessage(text);
    setTimeout(() => setMessage(""), 4000);
  };

  const fetchAll = async () => {
    try {
      const [docsResp, profileResp] = await Promise.all([
        API.get(`/kb/${user.id}`),
        API.get(`/onboarding/${user.id}`),
      ]);
      setDocs(docsResp.data || []);
      setConsentGiven(Boolean(profileResp.data?.consent_given));
    } catch (error) {
      console.log(error);
      showMessage("Could not load your documents.");
    }
  };

  useEffect(() => {
    fetchAll();
  }, []);

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const resp = await API.post(`/kb/upload/${user.id}`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      if (resp.data.index_status === "pending_consent") {
        showMessage("Saved. Turn on consent in My Profile to use it in chat.");
      } else {
        showMessage("Uploaded and ready.");
      }
      await fetchAll();
    } catch (error) {
      console.log(error);
      showMessage(error?.response?.data?.detail || "Upload failed.");
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const toggleSharing = async (doc) => {
    try {
      await API.patch(`/kb/${doc.id}/sharing`, {
        share_with_clinician: !doc.share_with_clinician,
      });
      await fetchAll();
    } catch (error) {
      console.log(error);
      showMessage("Could not update sharing.");
    }
  };

  const renameDoc = async (doc) => {
    const nextTitle = window.prompt("Edit title:", doc.title);
    if (!nextTitle || !nextTitle.trim()) return;
    try {
      await API.patch(`/kb/${doc.id}`, { title: nextTitle.trim() });
      showMessage("Title updated.");
      await fetchAll();
    } catch (error) {
      console.log(error);
      showMessage("Could not update title.");
    }
  };

  const exportData = async () => {
    try {
      const resp = await API.get(`/kb/${user.id}/export`);
      const blob = new Blob([JSON.stringify(resp.data, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `mindbridge_export_${user.id}.json`;
      a.click();
      URL.revokeObjectURL(url);
      showMessage("Data downloaded.");
    } catch (error) {
      console.log(error);
      showMessage("Download failed.");
    }
  };

  const deleteDoc = async (docId) => {
    try {
      const resp = await API.delete(`/kb/${docId}`);
      if (resp.data?.status === "partial_failure") {
        showMessage(
          resp.data.message || "Could not finish deleting. Please try again."
        );
      } else {
        showMessage("Deleted.");
      }
      await fetchAll();
    } catch (error) {
      console.log(error);
      showMessage("Could not delete.");
    }
  };

  const reindexAll = async () => {
    try {
      await API.post(`/kb/reindex/${user.id}`);
      showMessage("Refreshed.");
      await fetchAll();
    } catch (error) {
      console.log(error);
      showMessage(error?.response?.data?.detail || "Could not refresh.");
    }
  };

  return (
    <div
      className={`min-h-full px-8 py-6 pb-20 ${
        darkMode ? "bg-[#111827] text-white" : "bg-[#f5f5f7] text-black"
      }`}
    >
      <h1 className="text-4xl font-bold mb-2">My Notes & Files</h1>
      <p className={`mb-6 ${darkMode ? "text-gray-300" : "text-gray-500"}`}>
        Add notes or documents (.txt, .pdf, .docx). Everything stays private by default.
      </p>

      {!consentGiven && (
        <div className="mb-6 rounded-xl p-4 bg-amber-100 text-amber-900 text-sm">
          Turn on consent in <strong>My Profile</strong> to let MindBridge use these files in chat.
        </div>
      )}

      {message && (
        <div className="bg-[#DCEFE9] text-[#245247] px-4 py-3 rounded-xl mb-6 text-sm font-medium">
          {message}
        </div>
      )}

      <div
        className={`rounded-2xl p-5 mb-6 flex flex-wrap gap-4 items-center justify-between ${
          darkMode ? "bg-[#1f2937]" : "bg-white"
        }`}
      >
        <label className="bg-[#2D6658] hover:bg-[#245247] text-white px-5 py-3 rounded-xl cursor-pointer text-sm font-medium">
          {uploading ? "Uploading..." : "Upload file"}
          <input
            type="file"
            accept=".txt,.pdf,.docx"
            hidden
            disabled={uploading}
            onChange={handleUpload}
          />
        </label>

        <div className="flex gap-3 flex-wrap">
          <button
            onClick={exportData}
            className="bg-gray-600 hover:bg-gray-700 text-white px-5 py-3 rounded-xl text-sm font-medium"
          >
            Download data
          </button>

          <button
            onClick={reindexAll}
            disabled={!consentGiven}
            className={`px-5 py-3 rounded-xl text-sm font-medium ${
              consentGiven
                ? "bg-[#3A7A68] text-white hover:bg-[#2D6658]"
                : "bg-gray-300 text-gray-600 cursor-not-allowed"
            }`}
          >
            Refresh
          </button>
        </div>
      </div>

      <div className="flex flex-col gap-3">
        {docs.length === 0 ? (
          <div className={`rounded-2xl p-5 ${darkMode ? "bg-[#1f2937]" : "bg-white"}`}>
            No files added yet.
          </div>
        ) : (
          docs.map((doc) => (
            <div
              key={doc.id}
              className={`rounded-2xl p-5 shadow-sm flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 ${
                darkMode ? "bg-[#1f2937]" : "bg-white"
              }`}
            >
              <div>
                <h3 className="font-semibold text-lg">{doc.title}</h3>
                <p className={`text-sm ${darkMode ? "text-gray-400" : "text-gray-500"}`}>
                  {SOURCE_LABELS[doc.source_type] || "Item"} ·{" "}
                  {STATUS_LABELS[doc.index_status] || "Saved"}
                </p>
              </div>

              <div className="flex items-center gap-3 flex-wrap">
                {user.role === "patient" && (
                  <label className="flex items-center gap-2 text-sm">
                    <input
                      type="checkbox"
                      checked={Boolean(doc.share_with_clinician)}
                      onChange={() => toggleSharing(doc)}
                    />
                    Share with clinician
                  </label>
                )}

                <button
                  onClick={() => renameDoc(doc)}
                  className="bg-[#3A7A68] hover:bg-[#2D6658] text-white px-4 py-2 rounded-xl text-sm"
                >
                  Edit
                </button>

                <button
                  onClick={() => deleteDoc(doc.id)}
                  className="bg-red-500 hover:bg-red-600 text-white px-4 py-2 rounded-xl text-sm"
                >
                  Delete
                </button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}

export default PersonalKB;
