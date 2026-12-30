import { useEffect, useState } from "react";
import API from "../api/api";
import OnboardingFlow from "../components/OnboardingFlow";

function Onboarding({ darkMode }) {
  const user = JSON.parse(localStorage.getItem("user"));
  const [clinicians, setClinicians] = useState([]);
  const [assignments, setAssignments] = useState([]);
  const [message, setMessage] = useState("");

  const showMessage = (text) => {
    setMessage(text);
    setTimeout(() => setMessage(""), 4000);
  };

  const loadAssignments = async () => {
    if (!user || user.role !== "patient") return;
    try {
      const [cResp, aResp] = await Promise.all([
        API.get("/assignments/clinicians"),
        API.get("/assignments"),
      ]);
      setClinicians(cResp.data || []);
      setAssignments(aResp.data || []);
    } catch (error) {
      console.log(error);
    }
  };

  useEffect(() => {
    loadAssignments();
  }, []);

  const assignedIds = new Set(assignments.map((a) => a.clinician_id));

  const toggleAssignment = async (clinicianId) => {
    try {
      if (assignedIds.has(clinicianId)) {
        await API.delete(`/assignments/${clinicianId}`);
        showMessage("Clinician access revoked.");
      } else {
        await API.post(`/assignments/${clinicianId}`);
        showMessage("Clinician assigned.");
      }
      await loadAssignments();
    } catch (error) {
      console.log(error);
      showMessage("Failed to update clinician assignment.");
    }
  };

  return (
    <OnboardingFlow
      mode="edit"
      darkMode={darkMode}
      extraFooter={
        user?.role === "patient" ? (
          <div
            className={`rounded-2xl border p-5 mt-6 mb-10 ${
              darkMode ? "bg-[#1e293b] border-gray-700 text-white" : "bg-[#F9FBFB] border-[#CBD6DA] text-[#13262D]"
            }`}
          >
            <h2 className="text-xl font-bold mb-1">
              Assigned clinicians
            </h2>
            <p className={`text-xs mb-3 ${darkMode ? "text-gray-400" : "text-[#5A6E76]"}`}>
              Only clinicians you explicitly assign can view items you choose to share.
            </p>
            {message && (
              <div className="mb-3 rounded-xl px-3 py-2 text-xs bg-[#E3EFF0] text-[#13262D]">
                {message}
              </div>
            )}
            {clinicians.length === 0 ? (
              <p className="text-xs text-[#5A6E76]">No clinicians available yet.</p>
            ) : (
              <div className="flex flex-col gap-2">
                {clinicians.map((c) => {
                  const isAssigned = assignedIds.has(c.id);
                  return (
                    <div
                      key={c.id}
                      className={`flex items-center justify-between px-4 py-3 rounded-xl border ${
                        darkMode ? "border-gray-700" : "border-[#CBD6DA]"
                      }`}
                    >
                      <span className="text-sm font-medium">{c.username}</span>
                      <button
                        type="button"
                        onClick={() => toggleAssignment(c.id)}
                        className={`px-3.5 py-1.5 rounded-xl text-xs font-medium text-white ${
                          isAssigned ? "bg-[#A33A2B]" : "bg-[#2B7A83]"
                        }`}
                      >
                        {isAssigned ? "Revoke access" : "Assign clinician"}
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        ) : null
      }
    />
  );
}

export default Onboarding;
