import { Link } from "react-router-dom";
import OnboardingFlow from "../components/OnboardingFlow";

function Signup({ darkMode }) {
  return (
    <OnboardingFlow
      mode="signup"
      darkMode={darkMode}
      extraFooter={
        <p
          className={`text-sm text-center mt-4 pb-6 ${
            darkMode ? "text-gray-300" : "text-[#5A6E76]"
          }`}
        >
          Already have an account?{" "}
          <Link to="/login" className="text-[#2B7A83] font-medium hover:underline">
            Login
          </Link>
        </p>
      }
    />
  );
}

export default Signup;
